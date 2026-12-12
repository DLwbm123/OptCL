"""Apply a minimax correction to task-start versus proposed affine maps.

No class IDs, labels, saved panels, or frozen base-model copies are kept.
Convolution taps share their input-channel metric. A low-rank layer is a
module with a *fixed* scalar scale and trainable FP32 matrices a and b.
"""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from .minimax import Basis, Frontier, Moment, rank_coordinates, summarize


def array(value):
    return value.detach().cpu().numpy().astype(np.float64,copy=False)


def tensor(value,like):
    return torch.as_tensor(np.ascontiguousarray(value),dtype=torch.float64,device=like.device)


@torch.no_grad()
def panel_moments(layers,observe,lengths=None,width=8):
    """Statistics of the input channels. Supply unpadded lengths for one token batch."""
    moments = [[] for _ in layers]
    def collector(i):
        def hook(layer,inputs):
            x = inputs[0].detach().float()
            if x.ndim==4:
                x = x.flatten(2).transpose(1,2)
            elif x.ndim==2:
                x = x[:,None,:]
            if x.ndim!=3:
                raise ValueError("need images, sequences, or feature rows")
            if lengths is not None:
                if len(lengths)!=len(x):
                    raise ValueError("length mask must refer to this batch")
                valid = torch.arange(x.shape[1],device=x.device)[None,:] < lengths[:,None]
                x = x*valid[:,:,None]
                size = lengths.float()[:,None]
            else:
                size = x.shape[1]
            moments[i].append((x.sum(1)/size,x.square().sum((1,2))[:,None]/size))
        return hook
    hooks = [layer.register_forward_pre_hook(collector(i)) for i,layer in enumerate(layers)]
    try:
        observe()
    finally:
        for hook in hooks:
            hook.remove()
    results = []
    for values in moments:
        if not values:
            raise ValueError("no panel passed through a controlled layer")
        xm,x2 = zip(*values)
        results.append(summarize(array(torch.cat(xm)),float(torch.cat(x2).double().mean()),width))
    return results


def matrix(w):
    # For a convolution, each spatial tap is a separate output group.
    return w.transpose(0,1).reshape(w.shape[1],-1).T


class Dense:
    def __init__(self,layer,metric):
        if isinstance(layer,nn.Conv2d):
            if layer.groups!=1:
                raise ValueError("grouped convolutions need separate per-group coordinates")
        elif not isinstance(layer,nn.Linear):
            raise TypeError(type(layer))
        self.weight = layer.weight
        self.start = matrix(layer.weight.detach()).clone()
        self.k = metric
        self.axes,self.fwd,self.back = [tensor(z,self.weight) for z in
                                       (metric.axes,metric.forward,metric.back)]

    def energies(self,x):
        specific = (x@self.fwd).square().sum(0)
        tail = (x.square().sum()-(x@self.axes).square().sum()).clamp_min(0.)
        return torch.cat((specific,tail[None]))

    def prepare(self):
        self.delta = matrix(self.weight).double()-self.start
        self.energy = self.energies(self.delta)
        return self.energy

    def apply(self,mix):
        d = self.delta
        ratio = tensor(mix[:len(self.k.h)],d)
        move = d*ratio[-1]+((d@self.fwd)*(ratio[:-1]-ratio[-1]))@self.back
        new = (self.start+move).to(self.weight.dtype)
        self.weight.copy_(new.T.reshape_as(self.weight.transpose(0,1)).transpose(0,1))
        written = new.double()-self.start
        result = torch.stack((self.energies(written),self.energies(written-d)))
        del self.delta
        return result


def factorize(left,right,b,a):
    """Closest balanced factors to the proposal in the scale-adjusted metric."""
    u,s,vt = np.linalg.svd(right,full_matrices=False)
    x = (left@u)*np.sqrt(s)
    z = np.sqrt(s)[:,None]*vt
    scale = np.sqrt(max(1e-30,np.linalg.norm(b))/max(1e-30,np.linalg.norm(a)))
    p,_,q = np.linalg.svd(x.T@(b/scale)+z@(scale*a).T,full_matrices=False)
    rot = p@q
    return scale*(x@rot),(rot.T@z)/scale


class Factored:
    def __init__(self,layer,metric):
        self.a,self.b = layer.a,layer.b
        self.b0,self.a0 = array(layer.b).copy(),array(layer.a).copy()
        self.k = metric

    def prepare(self):
        self.b1,self.a1 = array(self.b),array(self.a)
        state,self.q,self.small = rank_coordinates(self.k,self.b0,self.a0,self.b1,self.a1)
        return state

    def apply(self,mix,frame):
        weights = np.r_[mix[:len(self.k.h)-1],mix[-1]]
        x,y = self.small
        free = x+self.k.apply(y-x,weights)
        left,right = factorize(self.q@frame,frame.T@free,self.b1,self.a1)
        self.b.copy_(tensor(left,self.b))
        self.a.copy_(tensor(right,self.a))
        # Recompute in the *union with the rounded factors* to capture off-span error.
        b,a = array(self.b),array(self.a)
        q = np.linalg.qr(np.hstack((self.b0,self.b1,b)),mode="reduced")[0]
        old,new,live = ((q.T@l)@r for l,r in ((self.b0,self.a0),(self.b1,self.a1),(b,a)))
        h,c = self.k.h,self.k.c
        d = self.k.curve(new-old)
        return (self.k.curve(live-old)@h/(d@h),self.k.curve(live-new)@c/(d@c))


@dataclass
class Assessment:
    old: float
    new: float
    selected: object
    optimal: object
    fixed: object
    relaxed: object
    post: object

    def summary(self):
        p = self.selected
        metrics = dict(price=float(p.price),old=float(self.old),new=float(self.new),
                       worst=float(max(self.old,self.new)),dual=float(self.optimal.dual),
                       gap=float(self.optimal.gap),balance=abs(p.old-p.new),bridge=p.bridge,
                       rounding=max(abs(p.old-self.old),abs(p.new-self.new)),
                       fixed=self.fixed.value,relaxed=self.relaxed.value,post=self.post.value)
        if not np.isfinite(list(metrics.values())).all():
            raise ArithmeticError("nonfinite response estimate")
        return metrics


def pack(data,fill):
    return np.stack([np.pad(v,(0,max(map(len,data))-len(v)),constant_values=fill) for v in data])


def choose(problem,mode):
    optimal = problem.solve()
    fixed = problem.evaluate(.5)
    if problem.rank is not None:
        relaxed = problem.solve(relax=True)
        post = problem.evaluate(relaxed.price)
    else:
        relaxed = post = optimal
    selected = {"balanced":optimal,"equal":fixed,"isotropic":optimal,"truncate":post}[mode]
    return selected,optimal,fixed,relaxed,post


class Control:
    """Use one homogeneous collection of dense maps or equal-rank factor pairs."""
    def __init__(self,layers,mode="balanced",width=8):
        self.layers = tuple(layers)
        if mode not in ("balanced","isotropic","equal","truncate") or not self.layers:
            raise ValueError("invalid comparison")
        self.factored = hasattr(self.layers[0],"a") and hasattr(self.layers[0],"b")
        if self.factored:
            self.rank = self.layers[0].a.shape[0]
            if any(x.a.shape[0]!=self.rank or x.b.shape[1]!=self.rank or
                   x.a.shape[1]!=self.layers[0].a.shape[1] or x.b.shape[0]<2*self.rank
                   for x in self.layers):
                raise ValueError("need equal input width, common rank and sufficient output width")
            params = [p for layer in self.layers for p in (layer.a,layer.b)]
        else:
            if mode=="truncate":
                raise ValueError("rank control needs factors")
            params = [layer.weight for layer in self.layers]
        if len({id(p) for p in params})!=len(params) or any(
                p.dtype!=torch.float32 or not p.requires_grad for p in params):
            raise ValueError("expected distinct live FP32 tensors")
        self.mode,self.width = mode,width
        self.memory,self.maps = [],[]
        self.tasks = 0
        self.open = False

    def read(self,observe,lengths):
        if self.mode=="isotropic":
            return [Moment(1.,np.empty((0,l.a.shape[1] if self.factored else l.weight.shape[1])))
                    for l in self.layers]
        return panel_moments(self.layers,observe,lengths,self.width)

    def begin(self,observe,lengths=None):
        if self.open:
            raise RuntimeError("previous task still open")
        if self.tasks:
            cls = Factored if self.factored else Dense
            current = self.read(observe,lengths)
            self.maps = [cls(layer,Basis(h,c)) for layer,h,c in zip(self.layers,self.memory,current)]
        self.open = True

    def finish(self,observe,lengths=None,remember=True):
        if not self.open:
            raise RuntimeError("no task to finish")
        self.maps = []
        if remember:
            panel = self.read(observe,lengths)
            self.memory = ([a.plus(b) for a,b in zip(self.memory,panel)] if self.memory else panel)
        self.tasks += 1
        self.open = False

    @property
    def retained(self):
        return sum(m.nbytes for m in self.memory)

    @torch.no_grad()
    def commit(self):
        if not self.open:
            raise RuntimeError("begin the task first")
        if not self.tasks:
            return {}
        states = [l.prepare() for l in self.maps]
        if self.factored:
            # QR on stacked, identical rows can leave floating-point residuals.
            # Detect a zero product change before compressing the input tail.
            indices = [i for i,l in enumerate(self.maps) for a,b in [l.small]
                       if np.linalg.norm(b-a)>1e-12*(np.linalg.norm(a)+np.linalg.norm(b))]
        else:
            indices = torch.stack([v.sum() for v in states]).nonzero().flatten().tolist()
        if not indices:
            return dict(unchanged=len(self.maps))
        active = [self.maps[i] for i in indices]
        states = [states[i] for i in indices]
        if self.factored:
            problem = Frontier.low_rank(states,self.rank)
            chosen = choose(problem,self.mode)
            loc = chosen[0]
            actual = [l.apply(w,u) for l,w,u in zip(active,loc.mixing,loc.frame)]
            old,new = np.mean(actual,0)
        else:
            h,c = [pack([getattr(l.k,key) for l in active],1.) for key in ("h","c")]
            a = np.split(array(torch.cat(states)),np.cumsum([len(z) for z in states])[:-1])
            problem = Frontier(h,c,pack(a,0.))
            chosen = choose(problem,self.mode)
            output = [l.apply(w) for l,w in zip(active,chosen[0].mixing)]
            totals = np.split(array(torch.cat(output,dim=1)),np.cumsum([x.shape[1] for x in output])[:-1],axis=1)
            old = np.mean([v[0]@l.k.h/(e@l.k.h) for l,v,e in zip(active,totals,a)])
            new = np.mean([v[1]@l.k.c/(e@l.k.c) for l,v,e in zip(active,totals,a)])
        return dict(Assessment(old,new,*chosen).summary(),unchanged=len(self.maps)-len(active))
