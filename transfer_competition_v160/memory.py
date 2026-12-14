"""Class-mean response to as-yet unknown readout rows. No old inputs at evaluation time."""
from dataclasses import dataclass
import torch
from torch.nn import functional as F


def basis(mean,row):
    u=F.normalize(row,dim=-1)
    v=F.normalize(mean-(mean*u).sum(-1,keepdim=True)*u,dim=-1)
    return torch.stack((u,v),dim=-2)


def pressure(h,w,b,c):
    # Columns 0..c-1 are the old labels, c..2c-1 the new rivals.
    z=h@w.T+b
    own=z[:,:c].diagonal()
    competitors=z[:,c:].logsumexp(1)
    return F.softplus(competitors-own).mean()


@dataclass
class Sketch:
    means: torch.Tensor
    axes: torch.Tensor
    factors: list

    def nbytes(self):
        arrays=[self.means,self.axes]+[t for layer in self.factors for t in layer]
        return sum(x.element_size()*x.numel() for x in arrays)

    def action(self,drift):
        sizes=[a.shape[1]*b.shape[1] for a,b,_ in self.factors]
        def project(d,a,b,s):
            m=d.reshape(a.size(1),b.size(1))
            return ((a.float()@m)*b.float()).sum(1)*s
        y=sum(project(d,*z) for d,z in zip(drift.split(sizes),self.factors))
        return y.reshape(self.axes.shape[:2])

    def adjoint(self,grad):
        def pull(a,b,s):
            return ((a.float().T*(s*grad.flatten()))@b.float()).flatten()
        return torch.cat([pull(*f) for f in self.factors])

    def feature(self,u):
        return self.means+(self.axes*u.unsqueeze(2)).sum(1)


def readout(t):
    return t.model.lm_head if t.text else t.model.fc


class Risk:
    def __init__(self,sketch,layer,old,new,drift):
        index=torch.cat([old,new])
        self.sketch=sketch
        self.c=len(old)
        self.w=layer.weight.detach().index_select(0,index).float()
        self.b=(layer.bias.detach().index_select(0,index).float() if layer.bias is not None
                else self.w.new_zeros(len(index)))
        self.center=sketch.action(drift).detach()

    def value(self,key,change):
        # With no transport, recompute the risk around the stationary mean.
        u=change if key=="stationary" else self.center+change
        h=self.sketch.feature(u)
        if key=="target":
            mask=(torch.arange(len(self.b),device=h.device)<self.c).float()
            return pressure(h,self.w*mask[:,None],self.b*mask,self.c)
        assert key in ("pressure","stationary")
        return pressure(h,self.w,self.b,self.c)

    def gradient(self,key):
        dx=torch.zeros_like(self.center,requires_grad=True)
        cost=self.value(key,dx)
        grad,=torch.autograd.grad(cost,dx)
        return self.sketch.adjoint(grad),float(cost.detach())


def collect(t,old,settings,batches,measuring,top_factor):
    assert settings["rank"]==1 and settings["axes"]==2
    layer=readout(t)
    ids=(t.task.fit if t.text else t.task.seq.fit)[0]
    if t.text:
        target=t.task.targets[torch.as_tensor(ids,device=old.device)]
    else:
        target=t.task.seq.lut[t.task.seq.train.y[ids]]
    means=[]
    frames=[]
    compressed=[]
    quality=[]
    # This short-lived hook never sees any T2 readout row or future task label.
    slot=[]
    def grab(module,args):
        slot.append(args[0])
    handle=layer.register_forward_pre_hook(grab)
    try:
        with measuring(t):
            for code in old:
                mask=target==code
                group=ids[mask.cpu().numpy() if t.text else mask]
                assert len(group)==(80 if t.text else 450)
                row=layer.weight[code].detach().float()
                mu=torch.zeros_like(row)
                with torch.no_grad():
                    for z,y in batches(t,group):
                        assert len(slot)==1 and (y==code).all()
                        mu+=slot.pop().float().sum(0)/len(group)
                frame=basis(mu,row)
                means.append(mu)
                frames.append(frame)
                grads=[[torch.zeros_like(p) for p in t.matrices] for _ in range(2)]
                for z,y in batches(t,group):
                    assert len(slot)==1 and (y==code).all()
                    value=frame@slot.pop().float().sum(0)/len(group)
                    for k,buf in enumerate(grads):
                        v=torch.autograd.grad(value[k],t.matrices,retain_graph=k==0)
                        for dst,g in zip(buf,v):
                            dst.add_(g)
                for grad in grads:
                    part=[top_factor(g,settings["power"]) for g in grad]
                    compressed.append(part)
                    quality.append(sum(s.double().square() for _,_,s in part)/
                                   sum(g.double().square().sum() for g in grad).clamp_min(1.e-30))
    finally:
        handle.remove()
    assert not slot
    factors=[tuple(torch.stack(entries) for entries in zip(*layers)) for layers in zip(*compressed)]
    memory=Sketch(torch.stack(means),torch.stack(frames),factors)
    assert len(factors)==len(t.matrices) and not memory.means.requires_grad
    return memory,dict(bytes=memory.nbytes(),energy=float(torch.stack(quality).mean()),
                       classes=len(means),axes=2,dimension=memory.means.shape[1])
