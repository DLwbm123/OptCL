"""Price the directions that move away from each exit. The solve accepts any set of new blocks."""
import torch
from history import cfg,tr,dot,sq,flat
from budget import Budget,SharedStep
from two_sides import unpack


def split(v,k):
    # Convert concatenated [batch, width, k*r] into [k, batch, width, r].
    return v.unflatten(-1,(k,-1)).permute(2,0,1,3)


def two_prices(x,l,f,v,d):
    """Full movement price and the part with non-negative directional derivative."""
    m,n=x.shape[-2:]
    r=v.size(-1)
    # P_j=I-V_j V_j^T. Never build a square projector.
    right=x.unsqueeze(0)@v
    full=tr(l)@x.unsqueeze(0)
    left=full-(tr(l)@right)@tr(v)
    origin=f-(tr(l)@d)@tr(v)
    a=(m*n/max(1,n-r))*sq(left) if n>r else torch.zeros_like(sq(right))
    b=n*sq(right)
    den=2*r*sq(x).clamp_min(1e-23)
    unsigned=(a+b).mean(0)/den
    outward=(a*(dot(left,origin)>=0)+b*(dot(right,d)>=0)).mean(0)/den
    return unsigned,outward


def distribute(w,p,stored,pool=False,neutral=False):
    q=(1+p).reciprocal()
    mass=w.sum()
    sw=w*stored
    z=sw.sum()
    mu=(sw@q)/z.clamp_min(1e-24)
    mu=torch.where(z>1e-24,mu,torch.ones_like(mu))
    if pool:
        q=torch.where(stored,mu,q)
    mean=(w@q)/mass.clamp_min(1e-24)
    mean=torch.where(mass>1e-24,mean,torch.ones_like(mean))
    if neutral:
        scale=torch.where(stored,q/mu,1.)
    else:
        scale=q/mean
    realised=(w@scale)/mass.clamp_min(1e-24)
    cost=(w@(scale.square()/q))/mass.clamp_min(1e-24)
    target=((z/mu+mass-z)/mass.clamp_min(1e-24)) if neutral else mean.reciprocal()
    error=torch.maximum((realised-1).abs(),(cost-target).abs()/target.clamp_min(1e-24))
    return scale,realised,cost,torch.where(mass>1e-24,error,0.)


class Prices(Budget):
    def __init__(self,net,bank,seed,stage,spec):
        super().__init__(net,bank,seed,stage,spec)
        self.rule=spec["rule"]
        self.coords=[]
        self.amount=[]
        self.count=0
        for (_,y,t,_,_),v in zip(bank.left,bank.right[:-1]):
            self.amount.append(v.new_zeros((v.shape[0],2),dtype=torch.float64))
            if self.rule!="work_pool":
                l,d,mask=unpack(y,t)
                self.coords.append((split(l,stage),tr(split(tr(d),stage)),split(v,stage)))
                self.count+=int(mask.sum())
        self.stored=torch.ones(1+sum(u.size(0) for u in self.amount),dtype=torch.bool,device=self.v[0].device)
        self.stored[-1]=False

    def price(self,i,x,memory):
        if self.rule=="work_pool":
            return super().price(i,x,memory)
        l,f,v=self.coords[i]
        d=split(self.debt[i],self.tasks)*self.scale
        total,up=two_prices(x,l,f,v,d)
        self.amount[i].add_(torch.cat([total.flatten()[:,None],up.flatten()[:,None]],1).double())
        return total if self.rule=="unsigned" else up

    def solve(self,work,risk):
        return distribute(work,risk,self.stored,pool=self.rule in ("signed_pool","work_pool"),
                          neutral=self.rule=="signed_neutral")

    def update(self,i,delta,memory):
        if memory is not None and self.rule!="work_pool":
            l,f,_=self.coords[i]
            f.add_(tr(l)@delta.unsqueeze(0))
        super().update(i,delta,memory)


class SignedStep(SharedStep):
    @torch.no_grad()
    def signatures(self):
        values=super().signatures()
        if self.rule.rule!="work_pool":
            for group,(l,f,v) in zip(self.parts,self.rule.coords):
                w=torch.stack([flat(p) for p in group])
                values.append(f-tr(l)@w.unsqueeze(0))
        return values

    def verify(self,initial):
        metrics=super().verify(initial)
        if self.rule.rule!="work_pool":
            total=torch.cat(self.rule.amount,0)
            assert torch.isfinite(total).all() and (total[:,0]+1e-6>=total[:,1]).all()
            a,b=total.sum(0).tolist()
            assert a>0 and 0<=b<=a+1e-6
            metrics["allocation"].update(all_price=a,outward=b,kept=self.rule.count)
        return metrics


def test_signed():
    torch.manual_seed(649291)
    errors=[]
    for k in (1,4,9):
        b,m,n,r=3,9,13,4
        draw=lambda *shape: torch.randn(*shape,dtype=torch.float64)
        left=torch.linalg.qr(draw(k,b,m,r)).Q
        v=torch.linalg.qr(draw(k,b,n,r)).Q
        offset=draw(k,b,m,n)
        x=draw(b,m,n)
        # Dense reference using the original reference difference and two explicit projectors.
        d=offset@v
        packed=tr(left)@offset
        full,up=two_prices(x,left,packed,v,d)
        pv=v@tr(v)
        left_proj=left@tr(left)
        p=torch.eye(n,dtype=x.dtype)-pv
        a=left_proj@x@p
        c=x@pv
        one=m*n*sq(a)/(n-r)
        two=n*sq(c)
        denom=2*r*sq(x)
        direct=(one+two).mean(0)/denom
        sign=(one*(dot(offset,a)>=0)+two*(dot(offset,c)>=0)).mean(0)/denom
        errors.extend([(direct-full).abs().max().item(),(sign-up).abs().max().item()])
        reverse=two_prices(-x,left,packed,v,d)[1]
        errors.append((up+reverse-direct).abs().max().item())
        assert torch.equal(full,two_prices(x,left,packed*0,v,d*0)[1])
        for added in [0,1,2]:
            w=draw(b+added).abs()
            p=torch.cat([up.flatten(),w.new_zeros(added)])
            stored=torch.arange(len(w))<b
            free,_,_,err=distribute(w,p,stored)
            pooled,_,_,err2=distribute(w,p,stored,pool=True)
            fixed,_,_,err3=distribute(w,p,stored,neutral=True)
            assert torch.allclose(free[b:],pooled[b:],rtol=1e-12,atol=1e-12) and (fixed[b:]==1).all()
            errors.extend([float(e) for e in [err,err2,err3,(w[:b]@(free[:b]-pooled[:b])).abs(),
                  (w[:b]@(fixed[:b]-1.)).abs(),(free*(1+p)).std()]])
    assert max(errors)<1e-9
    return dict(signed_error=max(errors))
