"""Solve a two-split robust support problem in the weak row coordinate."""
import sys
from pathlib import Path
import torch

root = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root/"transfer_matrix_v167c"))
from signed import (base,cfg,study,setup,first_task,continuation,ConstrainedStep,
                    Inputs,Signed,observations,displacement,direction)
from matrix import tr, norm, dot, sq


def min_norm(a,b):
    h = a-b
    t = (-dot(b,h)/sq(h).clamp_min(1e-25)).clamp(0,1)
    return b+t*h, t


def unit_rows(x):
    return x/x.norm(dim=-1,keepdim=True).clamp_min(1e-20)


class TwoInputs(Inputs):
    def __init__(self,*args,net):
        super().__init__(*args)
        self.net = net
        self.counts = [0,0]

    def __call__(self,g,lr):
        index,which = divmod(self.calls,self.count)
        if which==self.count-1:
            a,b,c = observations(g,self.net.fc.bias.grad)
            if index==0:
                self.total = a.new_zeros(2,a.size(1))
                self.energy = b.new_zeros(1,1)
                self.weak = c.new_zeros(1,1)
            self.total[index%2].add_(a[0])
            self.counts[index%2]+=1
            self.energy.add_(b)
            self.weak.add_(c)
        return super().__call__(g,lr)


def measured(net,seq,seed,inputs):
    low = study.low
    try:
        trace = TwoInputs(study.high,len(base.group_weights(net))+1,seed,cfg,net=net)
        study.low = trace
        record,memory,stat = first_task(net,seq,seed,inputs)
        t0 = base.now()
        basis,record["law"] = trace.finish()
        assert trace.counts == [270,270]
        old = unit_rows(trace.total),trace.energy,trace.weak/cfg["steps"][0]
        assert all(torch.isfinite(v).all() for v in old)
        stat["input_seconds"] = base.now()-t0
        stat["total_seconds"] += stat["input_seconds"]
        stat["input_bytes"] = sum(v.numel()*v.element_size() for v in basis)
        stat["trace_bytes"] = sum(v.numel()*v.element_size() for v in old)
        stat["bytes"] += stat["input_bytes"]+stat["trace_bytes"]
        stat["weak"] = old[2].item()
        stat["energy"] = old[1].item()
    finally:
        study.low = low
        base.poly = study.high
    return record,memory,stat,basis,old


class Agreement(Signed):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.mask = self.trace.new_tensor([[1.],[0.]])
        self.more = self.trace.new_zeros(1,6)

    def constrain(self,i,g,x,weights,memory):
        if memory is not None:
            return super().constrain(i,g,x,weights,memory)
        self.count.add_(1)
        cross,e,h = observations(g,self.bias.grad[-g.shape[0]:])
        total,energy,weak = self.buffers
        total.add_(cross*self.mask)
        self.mask.neg_().add_(1)
        energy.add_(e)
        weak.add_(h)
        now = unit_rows(total)
        diff = now-self.trace
        a,b = diff[:1],diff[1:]
        d,t = min_norm(a,b)
        v = d*.5
        if self.name=="opposed":
            v = -v
        elif self.name=="average":
            v = .25*(a+b)
        elif self.name=="full_radius":
            v = direction(d)
        elif self.name=="neutral":
            v = torch.zeros_like(d)
        else:
            assert self.name in ("consensus","no_debt")
        ok = ((self.count>=self.cfg["window"]) & (self.old_weak<=self.cfg["weak"])
              & (weak<=self.cfg["weak"]*self.count) & (energy>1e-10)
              & (self.old_energy>1e-10) & (norm(g)>1e-10)
              & (now.norm(dim=1).amin()>.99) & (self.trace.norm(dim=1).amin()>.99))
        target = self.anchor+self.radius*v
        z = displacement(g,x,weights,self.q,target,self.cfg["relax"])*ok
        proposal = x+z
        err = dot(g,proposal-x).abs()/dot(g,x).abs().clamp_min(1e-19)
        drift = norm(z-z.mean(dim=0,keepdim=True))/norm(x).clamp_min(1e-19)
        self.peak.copy_(torch.maximum(self.peak,torch.cat([err,drift],1)))
        radius = norm(tr(self.q)@(weights+proposal)-self.anchor)
        p,q = now.mean(0,keepdim=True),self.trace.mean(0,keepdim=True)
        vals = [ok.float(),norm(z)/norm(x).clamp_min(1e-20),dot(now,self.trace)/2,
                norm(d),dot(v,p),dot(v,q),norm(tr(self.q)@(weights+proposal)-target),radius]
        self.info.add_(torch.cat(vals,1))
        lo = torch.minimum(dot(a,d),dot(b,d))-sq(d)
        self.more.add_(torch.cat([norm(v),norm((a+b)*.5),t,(t*(1-t)==0).float(),
                                  dot(direction(a),direction(b)),lo.abs()],1)*ok)
        return proposal

    def summary(self):
        s = super().summary()
        names = ["target_fraction","mid_length","mix","endpoint","direction_cosine","saddle_error"]
        s["fresh"].update(dict(zip(names,(self.more/self.info[:,:1].clamp_min(1)).flatten().tolist())))
        assert s["fresh"]["saddle_error"] < 1e-5 and s["fresh"]["target_fraction"]<=1.00001
        return s
