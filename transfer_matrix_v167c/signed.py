"""An online weak-row update using the joint matrix and bias gradient."""
import math
import sys
from pathlib import Path
import torch

root = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root/"transfer_matrix_v167"))
from run import base, cfg, study, setup, first_task, continuation, Action, ConstrainedStep, Inputs
from matrix import tr, norm, sq, dot


def direction(x):
    return x / norm(x).clamp_min(1e-20)


def mode(m,ref):
    return ref.new_full((m,1),1/math.sqrt(m))


def observations(g,b):
    # Equivalent to a cross term in the right Gram matrix of [G, grad_bias].
    b = b[:,None]
    scale = (sq(g)+sq(b)).clamp_min(1e-20)
    cross = tr(b)@g/scale
    energy = sq(b)/scale
    weak = sq(g.sum(0,keepdim=True))/sq(g).clamp_min(1e-20)
    return cross,energy,weak


def displacement(g,x,w,u,target,rate):
    a = tr(u)@g
    r = target-tr(u)@(w+x)
    # Exact CE has zero row sum. Project out the small residual under mixed precision.
    tangent = r - a * (dot(a,r)/sq(a).clamp_min(1e-30))
    return rate*(u@tangent)


class Trace(Inputs):
    def __init__(self,*args,net):
        super().__init__(*args)
        self.net = net
        self.total = None

    def __call__(self,g,lr):
        if self.calls%self.count==self.count-1:
            obs = observations(g,self.net.fc.bias.grad)
            if self.total is None:
                self.total = [torch.zeros_like(v) for v in obs]
            for buf,val in zip(self.total,obs):
                buf.add_(val)
        return super().__call__(g,lr)


def measured_first(net,seq,seed,inputs):
    low = study.low
    try:
        trace = Trace(study.high,len(base.group_weights(net))+1,seed,cfg,net=net)
        study.low = trace
        record,memory,stat = first_task(net,seq,seed,inputs)
        t0 = base.now()
        basis,record["law"] = trace.finish()
        stat["input_seconds"] = base.now()-t0
        stat["total_seconds"] += stat["input_seconds"]
        stat["input_bytes"] = sum(v.numel()*v.element_size() for v in basis)
        stat["bytes"] += stat["input_bytes"]
        cross,energy,weak = trace.total
        old = (direction(cross),energy,weak/cfg["steps"][0])
        stat["trace_bytes"] = sum(v.numel()*v.element_size() for v in old)
        stat["bytes"] += stat["trace_bytes"]
        stat["weak"] = old[2].item()
        stat["energy"] = energy.item()
        assert all(torch.isfinite(v).all() for v in old)
    finally:
        study.low = low
        base.poly = study.high
    return record,memory,stat,basis,old


class Signed(Action):
    """Generic persistent-matrix solve and a conditional rule for aligned expanding affine blocks."""
    def __init__(self,name,cfg,basis,seed,net,old):
        super().__init__(name,cfg,basis,seed,net)
        # In this network only the expanded output has a matching bias and a new row block.
        self.arm = "fresh" if name=="no_debt" else "shared"
        self.trace,self.old_energy,self.old_weak = old
        self.bias = net.fc.bias
        with torch.no_grad():
            old_w = net.fc.weight[:-self.initial.size(0)]
            assert old_w.shape==self.initial.shape
            self.q = mode(old_w.size(0),old_w)
            self.anchor = tr(self.q)@old_w
            self.radius = norm(tr(self.q)@self.initial-self.anchor)
        gen = torch.Generator(device="cuda").manual_seed(seed+cfg["trace_seed"])
        self.random = direction(torch.randn(self.anchor.shape,device=self.anchor.device,generator=gen))
        self.buffers = [torch.zeros_like(v) for v in old]
        self.count = torch.zeros_like(self.radius)
        self.info = self.radius.new_zeros((1,8))
        self.peak = self.radius.new_zeros((1,2))

    def constrain(self,i,g,x,weights,memory):
        if memory is not None:
            return super().constrain(i,g,x,weights,memory)
        self.count.add_(1)
        for buf,v in zip(self.buffers,observations(g,self.bias.grad[-g.shape[0]:])):
            buf.add_(v)
        total,energy,weak = self.buffers
        p = direction(total)
        contrast = p-self.trace
        d = direction(contrast)
        if self.name=="reverse":
            d = -d
        elif self.name=="random_sign":
            d = self.random
        elif self.name=="same":
            d = torch.zeros_like(d)
        elif self.name=="current_only":
            d = p
        else:
            assert self.name in ("directed","no_debt")
        ok = ((self.count>=self.cfg["window"]) & (self.old_weak<=self.cfg["weak"])
              & (weak<=self.cfg["weak"]*self.count) & (energy>1e-10)
              & (self.old_energy>1e-10) & (norm(contrast)>1e-6) & (norm(g)>1e-10))
        target = self.anchor+self.radius*d
        z = displacement(g,x,weights,self.q,target,self.cfg["relax"])*ok
        proposal = x+z
        err = dot(g,proposal-x).abs()/dot(g,x).abs().clamp_min(1e-19)
        drift = norm(z-z.mean(dim=0,keepdim=True))/norm(x).clamp_min(1e-19)
        self.peak.copy_(torch.maximum(self.peak,torch.cat([err,drift],1)))
        radius = norm(tr(self.q)@(weights+proposal)-self.anchor)
        vals = [ok.float(),norm(z)/norm(x).clamp_min(1e-20),dot(p,self.trace),
                norm(contrast),dot(d,p),dot(d,self.trace),norm(tr(self.q)@(weights+proposal)-target),radius]
        self.info.add_(torch.cat(vals,1))
        return proposal

    def update(self,i,delta,memory):
        if memory is not None:
            super().update(i,delta,memory)

    def summary(self):
        result = super().summary()
        n = self.cfg["steps"][1]
        assert self.count.item()==n and torch.isfinite(self.info).all() and self.peak.max()<1e-4
        names = ("active","relative_change","cosine","gap","current_action","past_action","residual","mean_radius")
        result["fresh"] = dict(zip(names,(self.info/n).flatten().tolist()))
        result["fresh"].update(weak=self.buffers[-1].item()/n,initial_radius=self.radius.item(),
                               progress_error=self.peak[0,0].item(),row_error=self.peak[0,1].item())
        return result
