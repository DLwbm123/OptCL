"""Project only the part of a matrix step that increases relative output imbalance."""
from pathlib import Path
import sys
import torch

root = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root/"matrix_channel_response_v184"))
from channels import right, observe, adapter
from geometry import inner, tr
from shared import Matrix as Base, Spectral


def center(w):
    return w-w.mean(-2,keepdim=True)


def radii(w,h,floor):
    z=center(w)
    zh=right(z,h)
    r=((z*zh).sum(-1,keepdim=True).clamp_min(0)+floor).sqrt()
    return r,zh


def distance(w,h,r0,floor):
    r,zh=radii(w,h,floor)
    gain=inner(r,r0)/inner(r0,r0)
    d=r-gain*r0
    normal=center(zh*(d/r))
    return .5*inner(d,d),normal,gain


def solve(g,n,metric):
    n=n/inner(n,n).sqrt().clamp_min(1e-20)
    transpose=g.shape[-2]>g.shape[-1]
    x,q=(tr(g),tr(n)) if transpose else (g,n)
    a=metric(x)
    y,v=a@x,a@q
    price=(-inner(y,q)).clamp_min(0)/inner(q,v).clamp_min(1e-20)
    z=y+price*v
    norm=inner(z,z).sqrt()
    y0=inner(y,y).sqrt()
    # A vanishing residual is a stationary point of the constrained problem.
    active=(norm>1e-6*y0)&(norm>1.e-20)
    u=torch.where(active,z/norm.clamp_min(1.e-20),0.)
    dot=inner(q,u)
    work=inner(x,u)
    zero=~active
    stats=(price>0,dot,work,zero)
    return (tr(u) if transpose else u),stats


def moment(c,old,unused):
    trace=c.trace()
    assert torch.isfinite(trace) and trace>0
    h=c/trace
    if old is not None:
        h=h+old
    return h,dict(d=h.size(0),energy=float(trace),mass=float(h.trace()))


def stack(ps,grad=False):
    return torch.stack([(p.grad if grad else p).reshape(p.size(0),-1) for p in ps])


class Operator(Spectral):
    @torch.no_grad()
    def __init__(self,model,stage,plan,memory):
        super().__init__(model,stage,plan)
        self.factors=[]
        self.audit=[]
        self.floor=plan["floor"]
        self.minimum=self.total.new_zeros(2)
        for ps in self.groups:
            assert all(p.shape==ps[0].shape for p in ps)
            h=torch.stack([memory[p] for p in ps])/stage
            w=stack(ps)
            r0,_=radii(w,h,self.floor)
            self.factors.append((h,r0))
            self.audit.append(self.total.new_zeros(len(ps),5))

    def kernel(self):
        steps,stats=[],[]
        for ps,(h,r0),audit in zip(self.groups,self.factors,self.audit,strict=True):
            w,g=stack(ps),stack(ps,True)
            _,normal,_=distance(w,h,r0,self.floor)
            u,(active,residual,work,zero)=solve(g,normal,self.metric)
            size=self.plan["target"]*self.rate/self.plan["rate"]*w[0].numel()**.5
            new=w-size*u
            for p,v in zip(ps,new.unbind(0),strict=True):
                p.copy_(v.view_as(p))
            d=new-w
            dc=center(d)
            quadratic=.5*inner(dc,right(dc,h))
            cross=inner(d,normal)
            audit.add_(torch.cat([active.to(g),zero.to(g),quadratic,cross,cross.clamp_min(0)],-1).flatten(1).double())
            steps.append(torch.cat((inner(d,d),inner(g,g),-inner(d,g)),-1).flatten(1))
            stats.append(torch.cat([residual,work],-1).flatten(1))
        for p in self.vectors:
            p.add_(p.grad*self.vector_rate)
        self.minimum.copy_(torch.minimum(self.minimum,torch.cat(stats).amin(0).double()))
        a,b,c=torch.cat(steps).double().sum(0).unbind()
        cos=c/(a*b).clamp_min(1e-48).sqrt()
        z=torch.stack([a.sqrt(),cos,cos,(b>0).double(),(c<0).double(),c,c])
        self.total.add_(z)
        self.peak.copy_(torch.maximum(self.peak,z))

    @torch.no_grad()
    def endpoints(self,params):
        result={}
        for ps,(h,r0),audit in zip(self.groups,self.factors,self.audit,strict=True):
            d,_,scale=distance(stack(ps).double(),h.double(),r0.double(),self.floor)
            for p,(active,zero,quad,cross,roundoff),dist,c in zip(
                    ps,audit.tolist(),d.flatten().tolist(),scale.flatten().tolist(),strict=True):
                result[p]=dict(active=active/self.calls,zero=zero/self.calls,quadratic=quad,
                          cross=cross,roundoff=roundoff,distance=dist,gain=c)
        return [result[p] for p in params]


class Matrix(Base):
    @torch.no_grad()
    def __init__(self,model,task,state,stage,book):
        super().__init__(model,task,state,stage,book)
        self.plan=state.plan
        self.params=adapter.shared(model,False)
        assert not self.private and state.rule=="relative"
        self.previous=getattr(state,"past",None)
        if stage:
            self.op=Operator(model,stage,self.plan,dict(zip(self.params,self.previous,strict=True)))

    @torch.no_grad()
    def finish(self):
        data=super().finish()
        records,items=[],[]
        if self.stage:
            records=self.op.endpoints(self.params)
            data["checks"]["min_normal"],data["checks"]["min_work"]=self.op.minimum.tolist()
        if self.stage+1 < self.state.task.n_chunks:
            # The common moment collector passes a final argument to its reducer.
            # Its value is ignored by moment. No inverse or trace-budget fit is done.
            self.state.past,items=observe(self.model,self.params,self.state.task._train_datasets[self.stage],
                    112487+13*self.state.job[3]+self.stage,dict(self.plan,radius=None),self.previous,moment)
            data["optimizer_history"]=sum(p.nbytes for p in self.state.past)
        data.update(relative=records,exposure=items)
        return data
