"""Matrix updates from gradients only, with a signed line and exact diagonal per side.

Public entry points are MatrixOptimizer.step() and MatrixOptimizer.finish_task().
Use one optimizer for the whole sequence. Replace genuinely new parameters as
new parameter objects; no tensor names or classifier metadata are consumed.
"""
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from matrix_channels_v172.geometry import Metric,inner,tr,cubic


def dot(u,v):
    return (u*v).sum(-1,keepdim=True)


def mv(a,x):
    return (a@x.unsqueeze(-1)).squeeze(-1)


def outer(u,v):
    return u.unsqueeze(-1)*v.unsqueeze(-2)


def unit(x):
    return x/dot(x,x).sqrt().clamp_min(1.e-20)


def merge(a,b):
    """One principal factor of aa' + bb' via its 2-by-2 Gram matrix.

    For tied orthogonal vectors we keep a. A global sign is immaterial.
    """
    diff=dot(a,a)-dot(b,b)
    cross=2*dot(a,b)
    pivot=diff.abs()+(diff.square()+cross.square()).sqrt()
    x=torch.where(diff>=0,pivot,cross)
    y=torch.where(diff>=0,cross,pivot)
    mag=(x.square()+y.square()).sqrt()
    pair=(x*a+y*b)/mag.clamp_min(1.e-20)
    return torch.where(mag>1.e-20,pair,a)


def observe(g):
    """Return the two exact diagonals and a signed factor per side."""
    sq=g.square()
    rows,cols=sq.sum(-1),sq.sum(-2)
    den=cols.sum(-1,keepdim=True).clamp_min(1.e-24)
    j=cols.argmax(-1,keepdim=True)
    start=g.gather(-1,j.unsqueeze(-2).expand(-1,g.size(-2),-1)).squeeze(-1)
    right=mv(tr(g),unit(start))
    left=mv(g,unit(right))
    scale=den.rsqrt()
    return rows/den,cols/den,left*scale,right*scale


def accumulate(state,g):
    dr,dc,ar,ac=observe(g)
    state[0].add_(dr)
    state[1].add_(dc)
    state[2].copy_(merge(state[2],ar))
    state[3].copy_(merge(state[3],ac))


def unpack(profile,m,n):
    return profile.split((m,n,m,n),dim=-1)


def finish(current,calls,previous=None):
    if calls<1:
        raise ValueError("No gradients to export")
    a,b,l,r=current
    a,b,l,r=a/calls,b/calls,l/(calls**.5),r/(calls**.5)
    if previous is not None:
        c,d,u,v=unpack(previous,a.shape[-1],b.shape[-1])
        a,b,l,r=a+c,b+d,merge(u,l),merge(v,r)
    return torch.cat([a,b,l,r],-1)


class Factor:
    """Apply F or F' along a leading matrix axis where F' M F = I."""
    def __init__(self,diag,h):
        n=h.size(-1)
        self.axis=h*(n**.5)
        self.scale=(1.+n*(diag-h.square()).clamp_min(0.)).rsqrt()
        self.u=self.scale*self.axis
        s=(1.+dot(self.u,self.u)).sqrt()
        self.mult=(s*(s+1.)).reciprocal()

    def symmetric(self,x):
        return x-outer(self.mult*self.u,mv(tr(x),self.u))

    def inward(self,x):
        return self.symmetric(x*self.scale.unsqueeze(-1))

    def outward(self,x):
        return self.symmetric(x)*self.scale.unsqueeze(-1)


class Rule:
    """Batched matrices of the same shape. All state updates support graph replay."""
    columns=("active","zero","base_work","base_common","work","common","cos","violation",
             "relative_length","predicted_energy","bound_error","left_fraction","right_fraction",
             "alignment","penalty","energy")

    @torch.no_grad()
    def __init__(self,w,mode,batches,prior=None):
        if mode not in {"full","shape","unsigned"}:
            raise ValueError(mode)
        assert w.ndim==3 and batches>=1
        self.mode,self.prior=mode,prior
        self.metric=Metric(w.device,w.dtype)
        self.scale=1.
        k,m,n=w.shape
        self.current=[w.new_zeros((k,d)) for d in (m,n,m,n)]
        if prior is not None:
            assert prior.shape==(k,2*(m+n)) and not prior.requires_grad
            a,b,l,r=unpack(prior,m,n)
            if mode=="unsigned":
                l,r=l.abs(),r.abs()
            self.left=Factor(a,l)
            self.right=Factor(b,r)
            self.start=self.read(w)
            self.left_fraction=dot(l,l)/a.sum(-1,keepdim=True).clamp_min(1.e-20)
            self.right_fraction=dot(r,r)/b.sum(-1,keepdim=True).clamp_min(1.e-20)

    def read(self,w):
        return mv(tr(w),self.left.axis),mv(w,self.right.axis)

    def inward(self,x):
        return tr(self.right.inward(tr(self.left.inward(x))))

    def outward(self,x):
        return tr(self.right.outward(tr(self.left.outward(x))))

    def response(self,w):
        a,b=self.read(w)
        a,b=a-self.start[0],b-self.start[1]
        risk=outer(self.left.axis,a)+outer(b,self.right.axis)
        energy=dot(a,a)+dot(b,b)
        return risk,energy.unsqueeze(-1)

    @torch.no_grad()
    def export(self,calls):
        return finish(self.current,calls,self.prior)

    @torch.no_grad()
    def update(self,w,g,lr,base,rms):
        assert g.shape==w.shape and lr>0 and base>0 and rms>0
        accumulate(self.current,g)
        size=lr/base*rms*w[0].numel()**.5
        swap=w.size(-2)>w.size(-1)
        if self.prior is None:
            x=tr(g).contiguous() if swap else g
            d=-lr*(self.metric(x)@x)
            d=d*(size/inner(d,d).sqrt().clamp_min(1.e-20))
            return w+(tr(d) if swap else d),None

        risk,energy=self.response(w)
        p,r=self.inward(g),self.inward(risk)
        if swap:
            p,r=tr(p),tr(r)
        nr=inner(r,r).sqrt()
        r=r/nr.clamp_min(1.e-20)
        A=self.metric(p)
        y,v=A@p,A@r
        signed=inner(r,y)
        price=(-signed).clamp_min(0.)/inner(r,v).clamp_min(1.e-20)
        if self.mode=="shape":
            price=price*0.
        z=y+price*v
        ny,nz=inner(y,y).sqrt(),inner(z,z).sqrt()
        denom=torch.maximum(ny,nz).clamp_min(1.e-20)
        u=z/denom
        old=y/ny.clamp_min(1.e-20)
        delta=-size*self.outward(tr(u) if swap else u)
        result=w+delta
        constraint=-inner(r,u)
        # Diagnostics use the actual floating-point write, not just the proposal.
        actual=result-w
        dl,dr=self.read(actual)
        quad=(dot(dl,dl)+dot(dr,dr)).unsqueeze(-1)
        change=2*inner(risk,actual)+quad
        violation=constraint if self.mode!="shape" else torch.zeros_like(constraint)
        work=-inner(g,actual)/size
        c=inner(u,old)/inner(u,u).sqrt().clamp_min(1.e-20)
        stats=torch.cat([(price>0).to(w),(nz<=1.e-20).to(w),inner(p,old),-inner(r,old),
                         work,constraint,c,violation,inner(actual,actual).sqrt()/size,
                         change/size**2,(change/size**2-1.).clamp_min(0.),
                         self.left_fraction.unsqueeze(-1),self.right_fraction.unsqueeze(-1),
                         inner(p,u)/inner(p,p).sqrt().clamp_min(1.e-20),price,energy],dim=-1)
        return result,stats.flatten(1)


class MatrixOptimizer(torch.optim.Optimizer):
    """Reference implementation for fixed or incrementally extended parameter lists.

    A tensor with no gradient is skipped. The default RMS applies per matrix
    before accounting for the metric. Set group lr for the outer schedule.
    """
    def __init__(self,params,mode="full",lr=.1,rms=.0002):
        if lr<=0 or rms<=0 or mode not in {"full","shape","unsigned"}:
            raise ValueError("Invalid optimizer settings")
        super().__init__(params,dict(lr=lr,base=lr,rms=rms,mode=mode,stage=0))
        self._rules={}

    def _open(self,p,group):
        st=self.state[p]
        rule=Rule(p.reshape(1,p.shape[0],-1),group["mode"],1,st.get("profile"))
        if "partial" in st:
            rule.current=st["partial"]
            if rule.prior is not None:
                rule.start=st["start"]
        else:
            st.update(partial=rule.current,calls=0)
            if rule.prior is not None:
                st["start"]=rule.start
        self._rules[p]=rule
        return rule

    @torch.no_grad()
    def step(self,closure=None):
        loss=None
        if closure is not None:
            with torch.enable_grad():
                loss=closure()
        for group in self.param_groups:
            lr=group["lr"]
            if lr<0:
                raise ValueError("Negative learning rate")
            if lr==0:
                continue
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.layout!=torch.strided or p.dtype not in (torch.float32,torch.float64):
                    raise TypeError("Use dense FP32 or FP64 parameters and gradients")
                if p.ndim<2:
                    p.add_(p.grad*(-lr*cubic(p.new_ones(()))*(.25 if group["stage"] else 1.)))
                    continue
                rule=self._rules.get(p) or self._open(p,group)
                w=p.reshape(1,p.shape[0],-1)
                result,_=rule.update(w,p.grad.reshape_as(w),lr,group["base"],group["rms"])
                p.copy_(result.reshape_as(p))
                self.state[p]["calls"]+=1
        return loss

    @torch.no_grad()
    def finish_task(self):
        for group in self.param_groups:
            for p in group["params"]:
                st=self.state.get(p)
                if st is None or "partial" not in st:
                    continue
                data=finish(st["partial"],st["calls"],st.get("profile"))
                st.clear()
                st["profile"]=data
            group["stage"]+=1
        self._rules.clear()

    def load_state_dict(self,state_dict):
        result=super().load_state_dict(state_dict)
        self._rules.clear()
        return result
