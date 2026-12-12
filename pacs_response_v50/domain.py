"""Response projection when all tasks have the very same output slots."""
import torch
from response_optimizer.step import contrast
from response_optimizer.blocks import group
from response_optimizer.qp import gram, box_minimum


def affine(x):
    return torch.cat([x.double(),x.new_ones((len(x),1),dtype=torch.double)],1)


def factor(x, history):
    d = x.size(1)-1
    penalty = (x[:,:-1]-x[:,:-1].mean(0)).square().sum()/d
    mat = x.T@x + len(x)*history
    mat.diagonal()[:-1].add_(penalty)
    return torch.linalg.cholesky(mat)


def regress(x, tri, target):
    return torch.cholesky_solve(x.T@target,tri)


@torch.no_grad()
def capture(model, data, pair):
    model.eval()
    bank, scores = [],[]
    hook = model.head.fc[0].register_forward_pre_hook(lambda _,x:bank.append(x[0].float()))
    try:
        for x,_ in data.batches(pair):
            with torch.autocast("cuda",dtype=torch.bfloat16):
                scores.append(model(x).float())
    finally:
        hook.remove()
    return affine(torch.cat(bank)), contrast(torch.cat(scores).double())


def coefficients(rows, target, x, tri):
    residual = target-x@regress(x,tri,target)
    q = (rows*residual).sum((1,2))
    g = 2*gram(rows,rows)
    a, log = box_minimum(torch.diag(q).cpu().numpy(),g.cpu().numpy())
    # box_minimum uses sum(q) in both objective constants. Here the true
    # constant is <Z,(I-P)Z>. Only the shared constant must be replaced.
    add = float((target*residual).sum()-q.sum())
    log["base"] += add
    log["loss"] += add
    return a,log


class DomainStep:
    @torch.no_grad()
    def __init__(self,model,data,pair,history):
        self.model,self.data,self.pair,self.history = model,data,pair,history
        head = model.head.fc[0]
        self.w0 = torch.cat([head.weight.double().T,head.bias.double()[None]],0)
        self.body = [(p,p.detach().clone(),group(name)) for name,p in model.backbone.named_parameters()]
        self.mid,self.last = [],[]
        hooks = [m.register_forward_pre_hook(lambda _,x,store=dest:store.append(x[0].detach().clone()))
                 for m,dest in ((model.backbone.layer3,self.mid),(model.backbone.layer4,self.last))]
        try:
            self.x,_ = capture(model,data,pair)
        finally:
            for h in hooks:
                h.remove()
        self.tri = factor(self.x,history)

    @torch.no_grad()
    def commit(self,carry=None,extra=False,allocator=None):
        model = self.model
        proposal, z = capture(model,self.data,self.pair)
        if carry is not None:
            z = z+carry
        back = model.backbone
        one,two = [],[]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            for u,v in zip(self.mid,self.last):
                one.append(model.head.pool(back.layer4(v)).flatten(1).float())
                two.append(model.head.pool(back.layer4(back.layer3(u))).flatten(1).float())
        points = [self.x,affine(torch.cat(one)),affine(torch.cat(two)),proposal]
        rows = contrast(torch.stack([r-l for l,r in zip(points,points[1:])])@self.w0)
        target = z-contrast(self.x@self.w0)
        if allocator is None:
            a,log = coefficients(rows,target,self.x,self.tri)
        else:
            if hasattr(allocator,"prepare"):
                allocator.prepare(self.x,self.w0)
            a,log = allocator(rows,target,self.x,self.tri,self.history)
        for p,p0,j in self.body:
            p.lerp_(p0,1.-float(a[j]))
        x,_ = capture(model,self.data,self.pair)
        before = contrast(x@self.w0)
        if hasattr(allocator,"amend"):
            b = allocator.amend(x,z-before,self.history,log)
        else:
            b = regress(x,factor(x,self.history),z-before)
        w = self.w0+b
        fc = model.head.fc[0]
        fc.weight.copy_(w[:-1].T)
        fc.bias.copy_(w[-1])
        log["fit"] = float((z-before-x@b).norm()/z.norm().clamp_min(1.e-12))
        log["historic_rms"] = float((b*(self.history@b)).sum().clamp_min(0.).sqrt())
        assert torch.isfinite(w).all()
        if extra:
            return x,log,z
        return x,log
