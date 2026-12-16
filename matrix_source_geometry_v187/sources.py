"""Route the two existing forward passes to distinct leaves sharing parameter storage."""
from pathlib import Path
import math
import sys
import torch

root = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root/"cifar_transfer_v180"))
from shared import Matrix as Base, Spectral, flat, loop
from geometry import inner


class Second:
    def __init__(self,model):
        self.model = model
        self.named = {n:p.detach().requires_grad_(True) for n,p in model.named_parameters()}
        self.lookup = {p:self.named[n] for n,p in model.named_parameters()}
        assert all(p.data_ptr()==v.data_ptr() and p is not v for p,v in self.lookup.items())
        self.calls = 0

    def __call__(self,x):
        assert self.model.training
        self.calls += 1
        return torch.func.functional_call(self.model,self.named,(x,))

    def clear(self):
        for v in self.lookup.values():
            if v.grad is not None:
                v.grad.zero_()


def two(p,q,metric,rule):
    """Hold the short-side polynomial at the total gradient for both controls."""
    total = p+q
    a = metric(total)
    up,uq = a@p,a@q
    u = up+uq
    eps = 1.e-24
    np = inner(p,up).clamp_min(eps)
    nq = inner(q,uq).clamp_min(eps)
    vp,vq = inner(p,u),inner(q,u)
    if rule=="guard":
        v = u+(-vp).clamp_min(0)/np*up+(-vq).clamp_min(0)/nq*uq
        scale = inner(u,u).sqrt()
    else:
        assert rule=="balance"
        v = up/np.sqrt()+uq/nq.sqrt()
        scale = (inner(up,up)/np+inner(uq,uq)/nq).sqrt()
    norm = inner(v,v).sqrt()
    v = torch.where(norm>scale*1.e-6,v/norm.clamp_min(1.e-20),torch.zeros_like(v))
    cp,cq = inner(p,v)/np.sqrt(), inner(q,v)/nq.sqrt()
    stats = torch.cat(((vp<0).float(), (vq<0).float(), (inner(p,q)<0).float(),
                       (cp < -1.e-5).float(), (cq < -1.e-5).float(), cp, cq,
                       nq.sqrt()/(np.sqrt()+nq.sqrt()),(norm<=1.e-6*scale).float()),dim=-1)
    return v,stats.reshape(-1,9)


class Operator(Spectral):
    def __init__(self,model,stage,plan,rule,second):
        super().__init__(model,stage,plan)
        self.split_rule = rule
        self.second = second
        self.audit = self.total.new_zeros(9)

    def kernel(self):
        results, probes = [],[]
        for ps in self.groups:
            w = torch.stack([flat(p) for p in ps])
            g = torch.stack([flat(p.grad) for p in ps])
            r = torch.stack([flat(self.second.lookup[p].grad) for p in ps])
            u, stats = two(g,r,self.metric,self.split_rule)
            probes.append(stats)
            scale = self.rate/self.plan["rate"]*self.plan["target"]*math.sqrt(w.size(-1)*w.size(-2))
            y = w-scale*u
            for p,z in zip(ps,y.unbind(0),strict=True):
                flat(p).copy_(z)
            dx = y-w
            total = g+r
            results.append(torch.cat((inner(dx,dx),inner(total,total),-inner(dx,total)),-1).reshape(-1,3))
        for p in self.vectors:
            p.add_((p.grad+self.second.lookup[p].grad)*self.vector_rate)
        d,g,work = torch.cat(results).double().sum(0).unbind()
        cos = work/(d*g).clamp_min(1.e-48).sqrt()
        z = torch.stack((d.sqrt(),cos,cos,(g>0).double(),(work<0).double(),work,work))
        self.total.add_(z)
        self.peak.copy_(torch.maximum(self.peak,z))
        self.audit.add_(torch.cat(probes).double().mean(0))

    def step(self,rate):
        if self.calls==0:
            self.ptrs = [p.grad.data_ptr() for p in self.second.named.values()]
        else:
            assert self.ptrs==[p.grad.data_ptr() for p in self.second.named.values()]
        super().step(rate)


class Matrix(Base):
    def __init__(self,model,task,state,stage,book):
        super().__init__(model,task,state,stage,book)
        assert not self.private and state.rule in ("guard","balance")
        self.second = Second(model) if stage else None
        if stage:
            self.op = Operator(model,stage,state.plan,state.rule,self.second)

    def zero_grad(self):
        super().zero_grad()
        if self.second:
            self.second.clear()

    def finish(self):
        data = super().finish()
        if self.second:
            assert self.second.calls == self.op.calls
            keys = ("negative_current","negative_replay","conflict","after_current","after_replay",
                    "progress_current","progress_replay","relative_replay","zero")
            stats = dict(zip(keys,(self.op.audit/self.op.calls).tolist(),strict=True))
            assert all(math.isfinite(v) for v in stats.values())
            data.update(split=stats, separated=self.second.calls)
        else:
            data.update(split={},separated=0)
        return data


def install(state):
    setup = loop.init
    def prepare(job,logger):
        cfg,module,runner = setup(job,logger)
        assert cfg.clip_grad_norm==0 and cfg.der_plus_plus["enable"]
        class Both(runner.DERPlusPlus):
            def replay_loss(self,model,device):
                assert state.opt.model is model and state.opt.stage>0
                return super().replay_loss(state.opt.second,device)
        runner.DERPlusPlus = Both
        return cfg,module,runner
    loop.init = prepare


class Study(loop.Run):
    def log(self,record,**kw):
        j = len(self.stages)
        prefix = f"task_summary/task_{j}/"
        if prefix+"time_s" in record:
            within = [float(record[prefix+"til_acc_on_t"+str(i)]) for i in range(j+1)]
            super().log(record,**kw)
            self.stages[-1]["within"] = within
        else:
            super().log(record,**kw)
