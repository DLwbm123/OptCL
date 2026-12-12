"""Account for false positive responses of newly written classification rows."""
import torch
from torch.nn import functional as F
from response_optimizer.step import transfer,contrast
from response_optimizer.qp import allocate


def aug(features):
    x = features.double()
    return torch.cat((x,x.new_ones((len(x),1))),dim=1)


def gram(features):
    x = aug(features)
    return x.T@x/len(x)


def design(x,history):
    h = aug(x)
    centered = h[:,:-1]-h[:,:-1].mean(0)
    rho = centered.square().sum()/(h.size(1)-1)
    q = h.T@h + len(x)*history
    q.diagonal()[:-1].add_(rho)
    return h,torch.linalg.cholesky(q)


def protected(x,y,history):
    h,tri = design(x,history)
    w = torch.cholesky_solve(h.T@y.double(),tri)
    return w[:-1].T.float(),w[-1].float()


def stored(x,w,b,history):
    v = torch.cat((w.T,b[None])).double()
    old = (v*(history@v)).sum()
    current = (aug(x)@v).square().sum()/len(x)
    return old,current


class Budget:
    def __init__(self,ctl,moment):
        self.x = ctl.x
        self.design,self.factor = design(self.x,moment)


def allocate_protected(points,fc,budget):
    # Unlike ordinary ridge, the intercept is in the historical penalty.
    # Input responses must not be centered over the sample dimension.
    from response_optimizer.qp import gram as pair,box_minimum
    rows = torch.stack([r-l for l,r in zip(points,points[1:])])
    current = contrast(rows@fc[-10:].T).double()
    rhs = budget.design.T@current.transpose(0,1).flatten(1)
    coeff = torch.cholesky_solve(rhs,budget.factor)
    pred = (budget.design@coeff).reshape(len(budget.x),3,10).transpose(0,1)
    k = pair(current,current-pred)
    k = (k+k.T)/2
    old = contrast((rows@fc[:-10].T).reshape(3,len(budget.x),-1,10)).double()
    g = pair(current,current)+pair(old,old)/old.size(2)
    a,log = box_minimum(k.cpu().numpy(),g.cpu().numpy())
    return a,log


@torch.no_grad()
def commit(ctl,panel,memory,arm,alt):
    from response_optimizer.cifar import strict
    fc = ctl.model.fc
    proposal,z = panel()
    points = ctl.proposal(proposal)
    with strict():
        if alt is not None:
            a,log = allocate_protected(points,fc.weight,alt)
        else:
            a,_,log = allocate(points,fc.weight,ctl,"memory")
        for p,p0,i in ctl.anchor:
            p.lerp_(p0,1.-float(a[i]))
        x,_ = panel()
        target = contrast(z[:,-10:])
        w,b = transfer(x,target)
        if memory is not None:
            old0,new0 = stored(x,w,b,memory)
            w1,b1 = protected(x,target,memory)
            old1,new1 = stored(x,w1,b1,memory)
            assert old1<=old0+1.e-6
            log.update(standard_old=float(old0),standard_new=float(new0),
                       protected_old=float(old1),protected_new=float(new1))
            if arm!="decision":
                w,b = w1,b1
        fc.weight[-10:].copy_(w)
        fc.bias[-10:].copy_(b)
        log["fit"] = float((F.linear(x,w,b)-target).norm()/target.norm().clamp_min(1.e-8))
    return x,log
