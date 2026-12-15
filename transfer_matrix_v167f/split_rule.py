"""Solve on orthogonal row components of the same evolving matrix."""
from pathlib import Path
import sys
import torch

root = Path(__file__).resolve().parent.parent
for directory in ("transfer_matrix_v167d","transfer_matrix_v167b"):
    sys.path.insert(0,str(root/directory))
from plane import Plane, Step, solve_both
from agreement import Agreement,measured,base,cfg,setup,continuation,ConstrainedStep
from matrix import tr,dot,norm,sq
from motion import solve


def remove_row(x,q,mask):
    return x-mask*(q@(tr(q)@x))


def contrast_step(g,x,v,d,q,mask,cap,strength,system):
    h,y,debt = (remove_row(t,q,mask) for t in (g,x,d))
    if system is None:
        z,r,ratio,_ = solve(h,y,v,debt,strength,cap)
    else:
        z,r,ratio = solve_both(h,y,v,debt,*system,cap)
    return z,r,ratio


class Split(Plane):
    def __init__(self,name,cfg,basis,seed,net,old):
        super().__init__(name,cfg,basis,seed,net)
        self.variant = name
        kind = "neutral" if name=="split_zero" else "consensus"
        # The warm-up is common to the two orthogonal coordinates.
        self.weak = Agreement(kind,dict(cfg,window=cfg["window"]+1),basis,seed,net,old)
        del self.weak.initial, self.weak.base, self.weak.random
        if name=="no_current":
            self.arm = "delay"
        self.maxima = self.weak.q.new_zeros(1,4)
        self.write_totals = self.weak.q.new_zeros(1,2)

    def constrain(self,i,g,x,weights,memory):
        if memory is not None:
            if self.ready and self.variant=="fresh_only":
                return x
            return super().constrain(i,g,x,weights,memory)
        w = self.weak
        raw = w.constrain(i,g,x,weights,memory)
        if not self.ready:
            return super().constrain(i,g,x,weights,memory)
        q = w.q
        ok = ((w.old_weak<=w.cfg["weak"]) & (w.buffers[2]<=w.cfg["weak"]*w.count)
              & (w.buffers[1]>1e-10) & (w.old_energy>1e-10) & (norm(g)>1e-10)
              & (w.buffers[0].norm(dim=1).amin()>1e-20) & (w.trace.norm(dim=1).amin()>.99))
        mask = torch.zeros_like(w.count) if self.variant=="unsplit" else ok.float()
        v,c,d = self.v[i],self.c[i],self.debt[i]
        system = None if self.variant=="no_current" else (c,*self.params[i])
        z,r,ratio = contrast_step(g,x,v,d,q,mask,self.cfg["cap"],self.cfg["lambda"],system)
        size = norm(x).clamp_min(1e-25)
        corrected = raw+z
        gx = dot(g,x).abs().clamp_min(1e-19)
        rel = dot(g,corrected-x).abs()/gx
        leak = mask*norm(tr(q)@z)/size
        weak_err = norm(remove_row(raw-x,q,torch.ones_like(mask)))/size
        overlap = dot(z,raw-x).abs()/sq(x).clamp_min(1e-25)
        self.maxima.copy_(torch.maximum(self.maxima,torch.cat([rel,leak,weak_err,overlap],1)))
        self.write_totals.add_(torch.cat([norm(raw-x)/size,norm(corrected-x)/size],1))
        after = r+z@v
        vals = [norm(z)/size,(ratio>self.cfg["cap"]).float(),norm(x+z)/size,
                sq(r),sq(after),sq(z),dot(g,z).abs()/gx,
                torch.relu(sq(after)-sq(r))/(sq(r)+1e-12),(dot(d,x@v)<0.).float()]
        row = torch.cat(vals,dim=-1).double()
        self.stats[i][...,:6].add_(row[...,:6])
        self.stats[i][...,6:8].copy_(torch.maximum(self.stats[i][...,6:8],row[...,6:8]))
        self.stats[i][...,8:].add_(row[...,8:])
        err = torch.cat([norm(z@c)/size,norm(x@c)/size],1)
        self.err[i].copy_(torch.maximum(self.err[i],err))
        return corrected

    def summary(self):
        result = super().summary()
        err,leak,vary,cross = self.maxima.tolist()[0]
        assert max(err,leak,vary)<1e-4
        if self.variant!="unsplit":
            assert cross<1e-4
        active_steps = self.cfg["steps"][1]-self.cfg["window"]
        side,total = (self.write_totals/active_steps).tolist()[0]
        result["fresh"].update(progress_all=err,leak=leak,row_error=vary,inner_product=cross,
                               active_steps=self.weak.info[0,0].item(),weak_ratio=side,combined_ratio=total,
                               target_fraction=self.weak.more[0,0].item()/self.weak.info[0,0].clamp_min(1.).item())
        return result
