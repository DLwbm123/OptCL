"""Per-class signed differential of the log odds against the true old label."""
import torch
from torch.nn import functional as F


def negative_margin(z,y):
    return z.scatter(1,y[:,None],-torch.inf).logsumexp(1)-z.gather(1,y[:,None]).flatten()


def top_factor(matrix,steps):
    m = matrix.detach().float().reshape(len(matrix),-1)
    j = m.square().sum(0).argmax()
    left = F.normalize(m[:,j],dim=0)
    for _ in range(steps):
        right = F.normalize(m.T@left,dim=0)
        left = F.normalize(m@right,dim=0)
    sigma = torch.dot(left,m@right)
    return left.half(),right.half(),sigma


def rebuild(triple):
    a,b,s = triple
    return torch.outer(a.float(),b.float())*s


def nbytes(t):
    return t.numel()*t.element_size()


class Summary:
    def __init__(self,steps):
        self.steps = steps
        self.factors = []
        self.intercept = []
        self.energy = []
        self.full_static = None

    @torch.no_grad()
    def record(self,score,gradient):
        # A separate full matrix for the fixed-weight ablation only.
        h = torch.cat([v.detach().flatten() for v in gradient])
        if self.full_static is None:
            self.full_static = torch.zeros_like(h)
        self.full_static.add_(h*score.sigmoid())
        group = [top_factor(v,self.steps) for v in gradient]
        e = sum(s.double()**2 for _,_,s in group)/h.double().square().sum().clamp_min(1.e-40)
        self.energy.append(float(e))
        self.factors.append(group)
        self.intercept.append(score.float().detach().clone())

    @torch.no_grad()
    def recover(self,params,drift,seed):
        sizes = [p.numel() for p in params]
        parts = [z.view(len(p),-1) for p,z in zip(params,drift.split(sizes))]
        prior = torch.stack(self.intercept)
        def response(group):
            return sum(s*(a.float()@(d@b.float())) for d,(a,b,s) in zip(parts,group))
        estimate = prior + torch.stack([response(g) for g in self.factors])
        weights = torch.stack([prior.sigmoid(),estimate.sigmoid()])
        scaled = weights/weights.sum(1,keepdim=True).clamp_min(1.e-30)
        assert (scaled.sum(1)>.999).all()
        static,dynamic = torch.zeros_like(drift),torch.zeros_like(drift)
        for c,row in enumerate(self.factors):
            f = torch.cat([rebuild(factor).flatten() for factor in row])
            static.add_(f*scaled[0,c])
            dynamic.add_(f*scaled[1,c])
        rng = torch.Generator(device=drift.device).manual_seed(seed)
        def signs(n):
            return torch.randint(2,(n,),device=drift.device,generator=rng)*2-1
        shuffled=[]
        for z,p in zip(dynamic.split(sizes),params):
            mat = z.reshape(len(p),-1)
            shuffled.append((signs(mat.shape[0])[:,None]*mat*signs(mat.shape[1])[None,:]).flatten())
        state_bytes = nbytes(prior)+sum(nbytes(x) for row in self.factors for triple in row for x in triple)
        stats = dict(bytes=state_bytes,full_bytes=nbytes(self.full_static),
                    classes=len(self.intercept),energy=sum(self.energy)/len(self.energy),
                    weight_move=float((scaled[1]-scaled[0]).abs().sum()/2),
                    effective_prior=float(1/scaled[0].square().sum()),
                    effective_dynamic=float(1/scaled[1].square().sum()),
                    forecast_shift=float((estimate-prior).abs().mean()))
        restored = {"static":static,"memory":dynamic,"shuffled":torch.cat(shuffled),
                    "full":self.full_static/weights[0].sum()}
        return restored,stats,prior,estimate


def lookup(y,cols):
    slots = torch.searchsorted(cols,y.contiguous())
    assert torch.equal(cols[slots],y)
    return slots


def new_losses(z,y,new):
    inside = F.cross_entropy(z.index_select(1,new),lookup(y,new),reduction="none")
    outside = F.softplus(z.index_fill(1,new,-torch.inf).logsumexp(1)-
                         z.gather(1,y[:,None]).flatten())
    return inside,outside


def compare_boundary(z,y,old,new):
    """An exact tie-aware decomposition of argmax correctness."""
    restricted = lambda c:c[z[:,c].argmax(1)]
    within = restricted(new)==y
    def beats(value,rival):
        real = z.gather(1,y[:,None]).flatten()
        return (real>value)|((real==value)&(y<rival))
    rival = restricted(old)
    old_win = beats(z.gather(1,rival[:,None]).flatten(),rival)
    outside = beats(*z.index_fill(1,new,-torch.inf).max(1))
    full = z.argmax(1)==y
    assert torch.equal(within&outside,full) and (outside<=old_win).all()
    return torch.stack([full,within,outside,old_win],1)
