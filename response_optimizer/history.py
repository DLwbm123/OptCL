"""A convex choice among task entry, previously accepted state and proposal."""
from copy import deepcopy
from itertools import product
import numpy as np
import torch
from torch.nn import functional as F
from .temporal import DualStep,balance
from .step import contrast,transfer
from .qp import gram,box_minimum


def faces():
    # A triangle has 3 vertices, 3 edges and one interior. For a face
    # parameterization c+R z, solve the free equations on its affine hull.
    choices = [((0,0),()), ((1,0),()), ((1,1),()), ((0,0),((1,0),)),
               ((1,0),((0,1),)), ((0,0),((1,1),)), ((0,0),((1,0),(0,1)))]
    groups = {}
    for specs in product(choices,repeat=3):
        c = np.array([p for p,_ in specs],float).reshape(6)
        directions = []
        for j,(_,directions_j) in enumerate(specs):
            for v in directions_j:
                x = np.zeros(6)
                x[2*j:2*j+2] = v
                directions.append(x)
        groups.setdefault(len(directions),[]).append((c,np.array(directions).reshape(-1,6).T))
    return [(np.array([v[0] for v in entries]),np.array([v[1] for v in entries]))
            for entries in groups.values()]


FACES = faces()
TIE = np.repeat(np.eye(3),2,axis=0)


def triangular(k,g,free=False,first=False):
    """k encodes the residual inner products, g the full response metric."""
    q = k.sum(1)
    tied,base = box_minimum(TIE.T@k@TIE,TIE.T@g@TIE)
    seed = TIE@tied
    candidates = [seed[None]]
    if free and not first:
        candidates.append(box_minimum(k,g)[0][None])
    elif not first:
        for c,r in FACES:
            if r.shape[2]:
                rt = r.transpose(0,2,1)
                lhs = rt@g@r
                rhs = rt@(q-c@g.T)[:,:,None]
                coeff = np.linalg.pinv(lhs,rcond=1.e-12)@rhs
                v = c+(r@coeff)[:,:,0]
                feasible = ((v>=-1.e-9)&(v<=1.+1.e-9)).all(1)
                feasible &= (v[:,::2]>=v[:,1::2]-1.e-9).all(1)
                v = v[feasible].clip(0.,1.)
                v[:,1::2] = np.minimum(v[:,1::2],v[:,::2])
            else:
                v = c
            candidates.append(v)
    array = np.concatenate(candidates)
    # Explicit contraction also keeps this small batched form out of the
    # platform GEMM path on machines with non-finite floating-point flags.
    losses = k.sum()+(array*(np.einsum("ni,ij->nj",array,g)-2*q)).sum(1)
    assert np.isfinite(losses).all()
    idx = 0 if losses.min()>=losses[0]-max(1.,abs(losses[0]))*1.e-13 else int(losses.argmin())
    v = array[idx]
    grad = (g@v-q).reshape(3,2)
    # Maximize <grad, v-y> over the product of vertices. Zero is optimal.
    minimum = (np.minimum(grad,0.).sum() if free else
               np.minimum(np.minimum(grad[:,0],grad.sum(1)),0.).sum())
    gap = (float(v@grad.ravel())-minimum)/max(np.linalg.norm(g),1.e-14)
    assert abs(gap)<1.e-6
    return v,dict(a=v.tolist(),base=float(losses[0]),loss=float(losses[idx]),
                  kkt=abs(float(gap)),tied=tied.tolist())


def solve(points,model,ctl):
    r = torch.stack([b-a for a,b in zip(points,points[1:])])
    head = model.fc.weight
    z = contrast(r@head[-10:].T).double()
    h = z-z.mean(1,keepdim=True)
    x = ctl.design
    w = torch.cholesky_solve(x.T@h,ctl.factor)
    k = gram(z,h-x@w)
    g = gram(z,z)
    if len(head)>10:
        old = contrast((r@head[:-10].T).reshape(len(r),len(x),-1,10)).double()
        g += gram(old,old)/old.size(2)
    v,log = triangular(((k+k.T)*.5).cpu().numpy(),g.cpu().numpy(),ctl.free,ctl.n==1)
    return v,r,log


class HistoryStep(DualStep):
    @torch.no_grad()
    def __init__(self,model,panel,loader,free):
        super().__init__(model,panel,loader)
        self.prev = deepcopy(self.origin)
        self.before = [p for p in self.prev.parameters()]
        assert len(self.before)==len(self.anchor)
        self.n = 0
        self.free = free

    @torch.no_grad()
    def proposal(self,candidate):
        origin,prev,live = self.origin,self.prev,self.model
        outputs = [[] for _ in range(5)]
        def early(m,x):
            return m.layer2(m.layer1(m.maxpool(m.relu(m.bn1(m.conv1(x))))))
        with torch.autocast("cuda",dtype=torch.bfloat16):
            for x,_ in self.loader():
                l = early(origin,x)
                m = origin.layer3(l)
                variants = (prev.layer4(m),live.layer4(m),
                            live.layer4(prev.layer3(l)),live.layer4(live.layer3(l)),
                            live.layer4(live.layer3(early(prev,x))))
                for u,v in zip(outputs,variants):
                    u.append(live.avgpool(v).flatten(1).float())
        return [self.x.float(),*[torch.cat(v) for v in outputs],candidate]

    @torch.no_grad()
    def commit(self,candidate,logits,measure,points):
        self.n += 1
        v,rows,log = solve(points,self.model,self)
        fc = self.model.fc
        target = contrast(logits[:,-10:])
        temporary = self.n==15 and fc.out_features>10
        if temporary:
            log.update(balance(rows,log["a"],fc.weight,self))
            self.q = [p.clone() for p,_,_ in self.anchor]
            self.target = target
        elif self.n==15:
            log.update(A=0.,B=0.,s=0.)
        for prev,(p,start,j) in zip(self.before,self.anchor):
            b,a = map(float,v[2*j:2*j+2])
            if b==a:
                p.lerp_(start,1.-a)
            else:
                p.copy_(start+b*(prev-start)+a*(p-prev))
            prev.copy_(p)
        actual = measure()
        w,b = transfer(actual,target)
        fc.weight[-10:].copy_(w)
        fc.bias[-10:].copy_(b)
        if temporary:
            self.accepted = self.before
            self.accepted_head = [p[-10:].clone() for p in fc.parameters()]
        predicted = points[0]+sum(float(c)*r for c,r in zip(v,rows))
        log["nonlinear"] = float((actual-predicted).norm()/(candidate-points[0]).norm().clamp_min(1.e-8))
        log["fit"] = float((F.linear(actual,w,b)-target).norm()/target.norm().clamp_min(1.e-8))
        return actual,log

    @torch.no_grad()
    def activate(self,s,slow,measure):
        if not s:
            return slow
        for q,prev,(p,_,_) in zip(self.q,self.before,self.anchor):
            p.copy_(prev).lerp_(q,s)
        x = measure()
        w,b = transfer(x,self.target)
        self.model.fc.weight[-10:].copy_(w)
        self.model.fc.bias[-10:].copy_(b)
        return x
