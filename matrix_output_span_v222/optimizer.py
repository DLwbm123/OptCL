"""One matrix rule for arbitrary dense gradients. No model, loss or data access."""
from pathlib import Path
import sys
import torch

root = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root))
from matrix_signed_metric_v209.optimizer import dot, unit, outer, mv, merge, Metric, inner, tr, cubic


def factor(g):
    """One signed right factor of the trace-normalized gradient Gram matrix."""
    energy = g.square().sum(-2)
    pivot = energy.argmax(-1,keepdim=True)
    start = g.gather(-1,pivot.unsqueeze(-2).expand(-1,g.size(-2),-1)).squeeze(-1)
    return mv(tr(g),unit(start))*energy.sum(-1,keepdim=True).clamp_min(1.e-24).rsqrt()


def project(d,a,u,q,mode):
    """Metric projection onto u z' (any z) or onto the single direction u q'."""
    row = mv(tr(d),u)
    if d.size(-2)<=d.size(-1):
        v = mv(a,u)
        left = v/dot(u,v).clamp_min(1.e-20)
        right = row if mode=="span" else q*dot(row,q)
    else:
        left = u
        if mode=="span":
            right = row
        else:
            v = mv(a,q)
            right = v*(dot(row,q)/dot(q,v).clamp_min(1.e-20))
    return outer(left,right)


def norm(x):
    return inner(x,x).sqrt()


class Rule:
    columns = ("coherence","active","length","work0","work","row_fraction","relative_work",
               "violation","removed","energy_fraction","axis_cosine","unknown")
    scale = 1.

    def __init__(self,w,mode,batches,prior=None):
        assert mode in ("span","scalar") and w.ndim==3 and batches>0
        self.mode,self.batches,self.prior = mode,batches,prior
        self.metric = Metric(w.device,w.dtype)
        self.current = torch.zeros_like(w[:,0,:])
        self.total = torch.zeros_like(w[:,:,0])
        self.count = self.total.new_zeros(len(w),1)
        self.sum_sq = torch.zeros_like(self.count)
        self.seen = w.new_zeros(())
        if prior is not None:
            assert prior.shape==self.current.shape and not prior.requires_grad
            self.axis = unit(prior)

    def partial(self):
        return [self.current,self.total,self.count,self.sum_sq,self.seen]

    def resume(self,values):
        self.current,self.total,self.count,self.sum_sq,self.seen = values

    def observe(self,g):
        # Device-side condition so the window closes inside CUDA graph replay.
        z = unit(mv(g,self.axis))
        s = dot(z,z)
        use = (self.seen<self.batches) & (s>.5)
        self.count.add_(use)
        self.sum_sq.add_(s*use)
        self.total.add_(z*use)
        self.seen.add_(1.)
        pairs = self.count*(self.count-1.)
        rho = ((dot(self.total,self.total)-self.sum_sq)/pairs.clamp_min(1.)).clamp(0.,1.)
        rho = torch.where(pairs>0,rho,0.)
        return unit(self.total),rho.unsqueeze(-1),z

    @torch.no_grad()
    def update(self,w,g,lr,base,rms):
        assert g.shape==w.shape and lr>0 and base>0 and rms>0
        self.current.copy_(merge(self.current,factor(g)))
        radius = lr/base*rms*w[0].numel()**.5
        swap = w.size(-2)>w.size(-1)
        x = tr(g).contiguous() if swap else g
        a = self.metric(x)
        y = -lr*(a@x)
        if self.prior is None:
            d = y*(radius/norm(y).clamp_min(1.e-20))
            return w+(tr(d) if swap else d),None

        d = tr(y) if swap else y
        u,rho,z = self.observe(g)
        p = project(d,a,u,self.axis,self.mode)
        proposed = d-rho*p
        size = norm(d).clamp_min(1.e-20)
        den = torch.maximum(size,norm(proposed))
        delta = proposed*(radius/den)
        w0 = -inner(g,d)
        work = -inner(g,proposed)
        row0 = mv(tr(d),u)
        err = mv(tr(proposed),u)-(1.-rho.squeeze(-1))*row0
        residual = err.norm(dim=-1,keepdim=True) if self.mode=="span" else dot(err,self.axis).abs()
        ratio = work/w0.clamp_min(1.e-24)
        before = w0/size
        data = torch.cat((rho,(rho>0).to(w),norm(proposed)/den,before,work/den,
                          row0.norm(dim=-1,keepdim=True).unsqueeze(-1)/size,ratio*size/den,
                          residual.unsqueeze(-1)/size,rho*norm(p)/size,1.-ratio,
                          dot(u,z).unsqueeze(-1),(w0<=1.e-24).to(w)),-1)
        return w+delta,data.flatten(1)

    @torch.no_grad()
    def export(self,calls):
        assert calls>0
        v = self.current/(calls**.5)
        return v if self.prior is None else merge(self.prior,v)


class MatrixOptimizer(torch.optim.Optimizer):
    """Pass the number of steps used to estimate a transition direction as window."""
    def __init__(self,params,window,mode="span",lr=.1,rms=.0002):
        if lr<=0 or rms<=0 or window<1 or int(window)!=window or mode not in ("span","scalar"):
            raise ValueError("Invalid optimizer arguments")
        super().__init__(params, dict(lr=lr,base=lr,rms=rms,stage=0,mode=mode,batches=int(window)))
        self.blocks = {}

    @torch.no_grad()
    def step(self,closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            if lr<0:
                raise ValueError("Negative learning rate")
            if lr==0:
                continue
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.layout!=torch.strided or p.dtype not in (torch.float32,torch.float64):
                    raise TypeError("Expected dense FP32 or FP64 gradients")
                if p.ndim<2:
                    p.add_(p.grad*(-lr*cubic(p.new_ones(()))*(.25 if group["stage"] else 1.)))
                    continue
                w = p.reshape(1,p.shape[0],-1)
                st = self.state[p]
                if p not in self.blocks:
                    block = Rule(w,group["mode"],group["batches"],st.get("profile"))
                    if "partial" in st:
                        block.resume(st["partial"])
                    else:
                        st.update(partial=block.partial(),calls=0)
                    self.blocks[p]=block
                result,_ = self.blocks[p].update(w,p.grad.reshape_as(w),lr,group["base"],group["rms"])
                p.copy_(result.reshape_as(p))
                st["calls"]+=1
        return loss

    @torch.no_grad()
    def finish_task(self):
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state.get(p)
                if st is None or "partial" not in st:
                    continue
                v = st["partial"][0]/(st["calls"]**.5)
                if "profile" in st:
                    v = merge(st["profile"],v)
                st.clear()
                st["profile"]=v
            group["stage"]+=1
        self.blocks.clear()

    def load_state_dict(self,state_dict):
        result = super().load_state_dict(state_dict)
        self.blocks.clear()
        return result
