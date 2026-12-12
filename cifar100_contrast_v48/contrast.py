"""A task-discrimination descent direction orthogonal to visible class contrasts."""
import torch
from torch.nn import functional as F


class Separator:
    @torch.no_grad()
    def __init__(self, head, entry, g, mode):
        u = F.normalize(entry.double(),dim=1)
        n = head.counts.sum()
        old = head.rhs.sum(1)/n
        new = u.mean(0)
        mu = .5*(old+new)
        cov = .5*(head.gram/n + u.T@u/len(u)) - torch.outer(mu,mu)
        cov.diagonal().add_(cov.trace()/len(mu))
        w = torch.linalg.solve(cov,.5*(new-old))
        if mode=="random":
            gen = torch.Generator(device=entry.device).manual_seed(8391+g)
            w = F.normalize(torch.randn(w.shape,device=w.device,dtype=w.dtype,generator=gen),dim=0)*w.norm()
        self.w, self.b = w.float(), -(mu@w).float()
        self.mode = mode
        self.before = float((u@self.w.double()+self.b).mean())
        self.check = None
        self.steps = 0

    @torch.no_grad()
    def end(self, x):
        return float((F.normalize(x.double(),dim=1)@self.w.double()+self.b).mean())

    def attach(self, layer, inputs):
        h = inputs[0]
        if layer.training and h.requires_grad:
            h.register_hook(lambda gradient:self.backward(h.detach(),gradient,layer.weight.detach()))

    @torch.no_grad()
    def backward(self,h,gradient,fc):
        saved = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            return self.direction(h,gradient,fc)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = saved

    def direction(self,h,gradient,fc):
        # Never autocast the orthogonal complement or its diagnostics.
        h0 = h.float()
        g = gradient.float()
        norm = h0.norm(dim=1,keepdim=True).clamp_min(1.e-8)
        u = h0/norm
        groups = fc.view(-1,10,h.shape[1])
        constraints = (groups[:,:9]-groups[:,9:]).flatten(0,1)
        # QR is a small factorization of d by 9t columns. The orthogonal
        # complement remains a valid subset even with dependent columns.
        residual = (1.-self.b-u@self.w[:,None])/norm
        projected, w = u, self.w
        if self.mode!="free":
            q = torch.linalg.qr(constraints.T,mode="reduced").Q
            w = w-q@(q.T@w)
            projected = u-(u@q)@q.T
        inner = (projected*w).sum(1,keepdim=True)
        tangent = w-projected*(inner/projected.square().sum(1,keepdim=True).clamp_min(1.e-12))
        drive = tangent*residual
        extra = drive*(g.norm()/drive.norm().clamp_min(1.e-12))
        returned = (g-extra).to(gradient.dtype)
        self.steps += 1
        if self.check is not None:
            actual = g-returned.float()
            values = {}
            for key,t in (("ideal",extra),("rounded",actual)):
                scale = t.norm().clamp_min(1.e-12)
                values[key+"_norm"] = scale/g.norm().clamp_min(1.e-12)
                values[key+"_orth"] = (t*g).sum().abs()/(scale*g.norm()).clamp_min(1.e-12)
                values[key+"_tangent"] = (u*t).sum(1).norm()/scale
                values[key+"_constraint"] = (t@constraints.T).norm()/(scale*constraints.norm()).clamp_min(1.e-12)
                values[key+"_descent"] = (t*(residual*self.w)).sum()
            self.check.append(dict(zip(values,torch.stack(list(values.values())).tolist())))
            self.check = None
        return returned
