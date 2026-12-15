"""Optional matrix rule replacing the right-side solve, including on newly introduced rows."""
import torch
from history import cfg,base,MultiStep,AllExits,flat,tr,sq,norm,dot
from response import contract
from verify import test
from outside import Envelope,EnvelopeStep,anchor,test_limits
from two_sides import Bilateral,BilateralStep,test_pair
from budget import Budget,SharedStep,test_budget
from signed import Prices,SignedStep,test_signed

outside_rules = ("radial","spectral","matched")
side_rules = ("side","now","side_length")
budget_rules = ("energy","work","pooled","raw")
sign_rules = ("signed","unsigned","signed_pool","signed_neutral","work_pool")


def apply(g,x,v,d,opt):
    rule = opt["rule"]
    debt = torch.zeros_like(d) if rule=="instant" else d
    z,info = contract(g,x,v,debt,cfg["rank"],opt["floor"])
    if rule=="length":
        result = x*(norm(z)/norm(x).clamp_min(1e-22))
    else:
        assert rule in ("ball","instant")
        result = z
    match = (norm(result)-norm(z)).abs()/norm(x).clamp_min(1e-20)
    return result,torch.cat((info,match),-1)


class Balls(AllExits):
    def __init__(self,net,bank,seed,stage,spec):
        super().__init__(net,bank,seed,stage)
        self.spec = spec
        self.totals = [v.new_zeros((*v.shape[:-2],1,12),dtype=torch.float64) for v in self.v]
        # No current basis, warm-up interval or low-dimensional system in this rule.
        del self.sketch,self.probes,self.err,self.stats

    def prepare(self,parts):
        assert not self._setup
        self.debt = [d/self.scale for d in self.prior]+[self.initial@self.v[-1]]
        del self.prior,self.initial
        self._setup = True

    def finish(self):
        self.ready=True

    def constrain(self,i,g,x,weights,memory):
        factor = self.spec["matrix"] if memory is not None else 1.
        z,info = apply(g,x*factor,self.v[i],self.debt[i],self.spec)
        dest = self.totals[i]
        dest[...,:8].add_(info[...,:8])
        dest[...,8:].copy_(torch.maximum(dest[...,8:],info[...,8:].double()))
        return z

    def check(self):
        rows = torch.cat([u.reshape(-1,12) for u in self.totals])
        assert len(rows) in (21,50) and torch.isfinite(rows).all()
        limits=rows[:,8:].amax(0)
        assert limits.max()<1e-4,limits
        result={}
        for tag,v in [("existing",rows[:-1]),("added",rows[-1:])]:
            a,b,c,xx,zz,q0,q1,delta = v[:,:8].sum(0).tolist()
            count=len(v)*cfg["steps"][1]
            result[tag] = dict(active=a/count,touched=b/count,capped=c/count,
                               proposed=xx,final=zz,excess=q0,residual=q1,change=delta)
        return dict(proposal=result,work_error=float(limits[0]),excess_error=float(limits[1]),
                    distance_error=float(limits[2]),matching_error=float(limits[3]))


class Update(MultiStep):
    def kernel(self):
        a=self.rule.spec["aux"]
        if a!=1:
            for p in self.vectors:
                p.grad.mul_(a)
        return super().kernel()

    def verify(self,initial):
        check=self.rule.check()
        metrics=self.telemetry()
        prev=max(z["max_error"] for z in metrics.values())
        delta=max((a-b).abs().max().item() for a,b in zip(initial,self.signatures()))
        assert max(delta,prev)<1e-4
        return dict(history_count=self.rule.tasks,signature_error=delta,previous_turn_error=prev,
                    prior_rank=self.rule.v[0].size(-1),**check)


def create(phase,arm,net,bank,seed,stage):
    opt=phase["arms"][str(arm)]
    if opt["rule"] in sign_rules:
        return SignedStep(net,seed,bank.left,Prices(net,bank,seed,stage,opt))
    if opt["rule"] in budget_rules:
        return SharedStep(net,seed,bank.left,Budget(net,bank,seed,stage,opt))
    if opt["rule"] in side_rules:
        return BilateralStep(net,seed,bank.left,Bilateral(net,bank,seed,stage,opt))
    if opt["rule"] in outside_rules:
        return EnvelopeStep(net,seed,bank.left,Envelope(net,bank,seed,stage,opt))
    if opt["rule"]=="previous":
        from __main__ import Change,Measure
        return Change(net,seed,bank,Measure(net,bank,seed,stage,opt["matrix"]),opt["aux"])
    return Update(net,seed,bank.left,Balls(net,bank,seed,stage,opt))


def leave(phase,arm,net,bank,stage,opt,seed):
    if phase["arms"][str(arm)]["rule"] in outside_rules:
        anchor(bank,stage,opt)
    return None


def validate(phase,prior):
    result={**test(),**test_limits(),**test_pair(),**test_budget(),**test_signed()}
    for name,spec in phase["arms"].items():
        if spec["rule"] in ("previous","reference"):
            continue
        cfg["steps"]=[42,42]
        for k in (1,9):
            net=prior.Tiny(k,20).cuda()
            bank=prior.tiny_bank(k,20)
            if spec["rule"] in outside_rules:
                bank.offset=[torch.randn(20,16,16,device="cuda")*.005]
            opt=create(phase,int(name),net,bank,31,k)
            sig=opt.signatures()
            for _ in range(42):
                for p in net.parameters():
                    if p.grad is None:
                        p.grad=torch.empty_like(p)
                    p.grad.normal_(std=.01)
                for p in net.fc.parameters():
                    p.grad[:-10].zero_()
                opt.step()
            opt.verify(sig)
            del opt,net
    return result
