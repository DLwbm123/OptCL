"""Projected gradient of a fitted all-class training objective."""
import torch
from torch.nn import functional as F
from response_optimizer.readout import JointReadout


class Directions:
    @torch.no_grad()
    def __init__(self, prior, x, y, task, mode):
        self.mode = mode
        self.offset = task*10 if mode=="current" else 0
        head = JointReadout(x.size(1),prior.rhs.size(1),x.device)
        if mode!="current":
            head.load_state_dict(prior.state_dict())
        head.observe(x,y-self.offset,(task+1)*10-self.offset)
        self.w = head.coef.float()
        self.b = head.intercept.float()
        self.steps = 0
        self.log = None

    def attach(self, layer, inputs):
        if layer.training and inputs[0].requires_grad:
            h = inputs[0].detach().float()
            target = self.target-self.offset
            inputs[0].register_hook(lambda grad:self.backward(h,layer.weight.detach(),target,grad))

    @torch.no_grad()
    def backward(self,h,fc,y,g):
        saved = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            return self.apply(h,fc,y,g)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = saved

    def raw(self,h,y):
        n = h.norm(dim=1,keepdim=True).clamp_min(1.e-8)
        u = h/n
        z = -(u@self.w+self.b)
        z.scatter_add_(1,y[:,None],z.new_ones((len(y),1)))
        r = z@self.w.T
        return (r-u*(r*u).sum(1,keepdim=True))/n

    def apply(self,h,fc,y,g):
        orig = g.float()
        r = self.raw(h,y)
        v = r if self.mode=="uncentered" else r-r.mean(0)
        groups = fc.view(-1,10,h.size(1))
        rows = (groups[:,:9]-groups[:,9:]).flatten(0,1)
        if self.mode!="unlocked":
            q = torch.linalg.qr(rows.T,mode="reduced").Q
            v = v-(v@q)@q.T
        d = v*(orig.norm()/v.norm().clamp_min(1.e-12))
        out = (orig-d).to(g.dtype)
        self.steps += 1
        if self.log is not None:
            effective = orig-out.float()
            norm = effective.norm().clamp_min(1.e-12)
            diag = dict(orth=(effective*orig).sum().abs()/(norm*orig.norm()).clamp_min(1.e-12),
                        bias=effective.sum(0).norm()/(norm*len(g)**.5),
                        relative=norm/orig.norm().clamp_min(1.e-12),
                        constraint=(effective@rows.T).norm()/(norm*rows.norm()).clamp_min(1.e-12),
                        cosine=(effective*r).sum()/(norm*r.norm()).clamp_min(1.e-12))
            bad = [k for k,v in diag.items() if not torch.isfinite(v)]
            if bad:
                print("diagnostic precision",self.steps,bad,flush=True)
                a, b, z, w = effective.double(), orig.double(), r.double(), rows.double()
                t = a.norm().clamp_min(1.e-12)
                safe = dict(orth=(a*b).sum().abs()/(t*b.norm()).clamp_min(1.e-12),
                            bias=a.sum(0).norm()/(t*len(b)**.5),
                            relative=t/b.norm().clamp_min(1.e-12),
                            constraint=(a@w.T).norm()/(t*w.norm()).clamp_min(1.e-12),
                            cosine=(a*z).sum()/(t*z.norm()).clamp_min(1.e-12))
                for key in bad:
                    diag[key] = safe[key]
            self.log.append(dict({k:float(v) for k,v in diag.items()},recomputed=bad))
            self.log = None
        return out
