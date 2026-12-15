"""One shared first-order budget across writable matrices with heterogeneous prior exposure."""
import torch
from history import cfg,MultiStep,AllExits,flat,tr,sq,dot,norm


def exposure(x,u,v):
    # v is the stacked right basis already divided by sqrt(k).
    # u maps from old tasks to the short side of the same matrix.
    k,r=u.size(0),u.size(-1)
    m,n=x.shape[-2:]
    left=sq(tr(u)@x.unsqueeze(0)).mean(0)
    right=sq(x@v)
    return (m*left+n*right)/((2*r)*sq(x).clamp_min(1e-23))


def allocate(work,risk,rule):
    q=(1+risk).reciprocal()
    total=work.sum().clamp_min(1e-24)
    mean_q=(work*q).sum().clamp_min(1e-24)/total
    if rule=="pooled":
        # Null test. Preserve total work of all matrices carrying a reference.
        share=(q[:-1]*work[:-1]).sum()/work[:-1].sum().clamp_min(1e-24)
        q=torch.cat([share.expand_as(q[:-1]),q[-1:]])
    if rule=="raw":
        scale=q
    elif rule=="work":
        scale=q/mean_q
    elif rule in ("pooled","energy"):
        scale=q/mean_q.sqrt()
    else:
        raise ValueError(rule)
    realised=(work*scale).sum()/total
    value=(work*scale.square()/q.clamp_min(1e-23)).sum()/total
    expected=1. if rule=="work" else mean_q if rule=="raw" else mean_q.sqrt()
    cost=mean_q.reciprocal() if rule=="work" else mean_q if rule=="raw" else 1.
    err=torch.maximum((realised-expected).abs(),(value-cost).abs()/cost)
    return scale,realised,value,err


class Budget(AllExits):
    def __init__(self,net,bank,seed,stage,spec):
        super().__init__(net,bank,seed,stage)
        self.spec=spec
        self.totals=self.v[0].new_zeros(10,dtype=torch.float64)

    def price(self,i,x,memory):
        return exposure(x,memory[0],self.v[i])

    def solve(self,work,risk):
        return allocate(work,risk,self.spec["rule"])


class SharedStep(MultiStep):
    def kernel(self):
        candidates=[]
        records=[]
        progress=[]
        price=[]
        for i,params in enumerate(self.parts):
            g=torch.stack([flat(p.grad) for p in params])
            weights=torch.stack([flat(p) for p in params])
            memory=self.history[i]
            x,diag=self.block(i,g,weights,memory)
            candidates.append((weights,x))
            records.append(diag)
            progress.append((-dot(g,x)).clamp_min(0).flatten())
            price.append(self.rule.price(i,x,memory).flatten())
        fc=self.net.fc
        w=fc.weight[-10:]
        before=w.clone()
        xnew,diag=self.block(len(self.parts),fc.weight.grad[-10:],w,None)
        wnew=(-dot(fc.weight.grad[-10:],xnew)).clamp_min(0).flatten()
        records.append(diag)
        progress.append(wnew)
        price.append(torch.zeros_like(wnew))
        work,risk=torch.cat(progress),torch.cat(price)
        scale,realised,value,error=self.rule.solve(work,risk)
        weights=work[:-1].sum().clamp_min(1e-24)
        measured=torch.stack([work.sum(),wnew[0],work@scale,(work[:-1]@scale[:-1])/weights,
                              scale[-1],risk[:-1].mean(),scale[:-1].std(unbiased=False),realised,value,error]).double()
        self.rule.totals[:9].add_(measured[:9])
        self.rule.totals[9].copy_(torch.maximum(self.rule.totals[9],measured[9]))
        n=0
        for i,(ps,(old,x)) in enumerate(zip(self.parts,candidates)):
            z=x*scale[n:n+len(ps),None,None]
            n+=len(ps)
            for p,step in zip(ps,z.unbind()):
                flat(p).add_(step)
            delta=torch.stack([flat(p) for p in ps])-old
            memory=self.history[i]
            memory[2].add_(tr(memory[1])@delta)
            self.rule.update(i,delta,memory)
        assert n==scale.numel()-1
        for p in self.vectors:
            p.add_(p.grad*(self.lr1*self.rule.spec["aux"]))
        w.add_(xnew*scale[-1])
        self.rule.update(len(self.parts),w-before,None)
        fc.bias[-10:].add_(fc.bias.grad[-10:]*self.lr1)
        return torch.cat(records,dim=0)

    def verify(self,initial):
        original=super().verify(initial)
        assert torch.isfinite(self.rule.totals).all()
        w,f,z,b,s,p,t,a,c,e=self.rule.totals.tolist()
        assert e<1e-4 and w>0,(e,w)
        n=cfg["steps"][1]
        original["allocation"]=dict(work=w,new_work=f,after=z,carried_scale=b/n,new_scale=s/n,
                                     pressure=p/n,scale_sd=t/n,mean_progress=a/n,mean_cost=c/n,error=e)
        return original


def test_budget():
    torch.manual_seed(671889)
    errors=[]
    for k in [1,4,9]:
        x=torch.randn(5,12,20,dtype=torch.float64)
        l=torch.linalg.qr(torch.randn(k,5,12,4,dtype=x.dtype)).Q
        v=torch.linalg.qr(torch.randn(k,5,20,4,dtype=x.dtype)).Q
        risk=exposure(x,l,v.permute(1,2,0,3).flatten(-2)/(k**.5)).flatten()
        ref=0.
        for i in range(k):
            ref=ref+(12*sq(tr(l[i])@x)+20*sq(x@v[i]))/(8*k*sq(x))
        errors.append(float((risk-ref.flatten()).abs().max()))
        w=torch.rand(6,dtype=x.dtype)
        z=torch.cat([risk,w.new_zeros(1)])
        steps={}
        for name in ("energy","work","pooled","raw"):
            steps[name],_,_,e=allocate(w,z,name)
            errors.append(float(e))
        errors.extend([float((w@(steps["energy"]-steps["pooled"])).abs()),
                       float((steps["energy"][-1]-steps["pooled"][-1]).abs())])
        # KKT stationarity for the cost-constrained maximizer.
        scaled=steps["energy"]*(1+z)
        errors.append(float((scaled-scaled.mean()).abs().max()))
    assert max(errors)<1e-11
    return dict(allocation_error=max(errors))
