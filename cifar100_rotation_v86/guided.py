"""Rotate the feature gradient without modifying the forward scores or CE labels."""
from copy import deepcopy
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from rotate import rotation
from response_optimizer.readout import JointReadout
from response_optimizer.frame import carry
from response_optimizer.temporal import DualStep
from response_optimizer.step import contrast


class Guided(DualStep):
    @torch.no_grad()
    def __init__(self,model,panel,loader,labels,base,mode,steps):
        super().__init__(model,panel,loader)
        self.bank=base
        self.mode=mode
        self.labels=labels
        self.steps=steps
        self.width=model.fc.out_features
        if self.width>10:
            if mode=="local":
                current=JointReadout(512,10,"cuda")
                current.observe(self.x.float(),labels%10,10)
                self.guide=current.coef.T.cpu().numpy()
            else:
                current=deepcopy(base)
                current.observe(self.x.float(),labels,self.width)
                self.guide=current.coef[:,self.width-10:self.width].T.cpu().numpy()
            self.refresh()
            self.handle=model.fc.register_forward_pre_hook(self.capture_input)

    @torch.no_grad()
    def refresh(self):
        w=self.model.fc.weight[-10:].double().cpu().numpy()
        l,r,self.log=rotation(w,self.guide,self.mode)
        self.left=torch.tensor(l,device="cuda",dtype=torch.float64)
        self.right=torch.tensor((r.T-np.eye(len(r)))@l.T,device="cuda",dtype=torch.float64)
        self.summary=torch.zeros(5,device="cuda",dtype=torch.float64)
        self.count=0

    def capture_input(self,module,inputs):
        if module.training and inputs[0].requires_grad:
            inputs[0].register_hook(self.redirect)

    @torch.no_grad()
    def redirect(self,grad):
        x=grad.double()
        y=x+(x@self.left)@self.right
        z=y.to(grad.dtype)
        g=z.double()
        # Track true post-rounding agreement and relative norm distortion.
        self.summary+=torch.stack((x.square().sum(),g.square().sum(),
                                    (x*g).sum(),(g-y).square().sum(),(y-x).square().sum()))
        self.count+=1
        return z

    @torch.no_grad()
    def commit(self,candidate,logits,measure,points):
        slow,r=super().commit(candidate,logits,measure,points)
        # Only diagnostic ratios are recomputed. Preserve the original
        # tensors and all training and evaluation decisions.
        fixed=[]
        if not np.isfinite(r["fit"]):
            target=contrast(logits[:,-10:])
            w=self.model.fc.weight[-10:]
            b=self.model.fc.bias[-10:]
            err=torch.nn.functional.linear(slow,w,b)-target
            r["fit"]=float(err.double().norm()/target.double().norm().clamp_min(1.e-8))
            fixed.append("fit")
        if not np.isfinite(r["nonlinear"]):
            pred=points[0]+sum(float(a)*(v-u) for a,u,v in zip(r["a"],points,points[1:]))
            r["nonlinear"]=float((slow-pred).double().norm()/
                                 (candidate-self.x).double().norm().clamp_min(1.e-8))
            fixed.append("nonlinear")
        if fixed:
            print("diagnostic norm",self.width//10,self.n,fixed,flush=True)
            assert all(np.isfinite(r[k]) for k in fixed)
            r["diagnostic64"]=fixed
        if self.width>10:
            assert self.count==self.steps
            a,b,c,d,e=self.summary.tolist()
            assert min(a,b)>0
            self.log.update(batches=self.count,rounding=(d/a)**.5,
                            relative_norm=(b/a)**.5,cosine=c/(a*b)**.5,
                            relative_update=(e/a)**.5)
            if self.mode!="direct" and not self.log["fallback"]:
                assert c/a+(d/a)**.5+1.e-8>=self.log["cosine_bound"]
            r["turn"]=self.log
            if self.n==15:
                self.handle.remove()
            else:
                self.refresh()
        if self.n==15:
            if self.width>10:
                new=carry(self.bank,self.x.float(),slow,self.labels,True)[0]
                # Avoid load_state_dict on lazily populated, nonpersistent coefficients.
                for k in ("rhs","gram"):
                    getattr(self.bank,k).copy_(getattr(new,k))
            self.bank.observe(slow,self.labels,self.width)
        return slow,r
