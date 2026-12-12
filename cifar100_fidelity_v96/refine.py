"""Keep the old response and original layer radius; improve current class contrasts."""
from pathlib import Path
import sys
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from solve import prepare,tensorize,solve_all,certificate
from axes import collect
from response_optimizer.temporal import DualStep
from response_optimizer.portfolio import build


class Refined(DualStep):
    @torch.no_grad()
    def __init__(self,model,panel,loader,labels,history,mode):
        super().__init__(model,panel,loader)
        self.labels=labels
        self.history=history
        self.mode=mode
        self.space={}
        if model.fc.out_features==10:
            return
        g=model.fc.out_features//10-1
        group=631902+g if mode=="shuffle" else None
        current=collect(model,loader,labels,group)
        assert len(history)==len(current)==20
        for (p,x),past in zip(current.items(),history):
            b=x.cpu().numpy()
            old=past.cpu().numpy() if mode!="open" else np.empty((len(b),0))
            assert old.shape==(len(b),0 if mode=="open" else g*10)
            self.space[p]=tensorize(prepare(old,b),p.device)

    def allocation(self,points):
        a,expected,log=super().allocation(points)
        self.rates=a
        return a,expected,log

    @torch.no_grad()
    def adjust(self,proposals,s):
        rows=[]
        problems=[]
        for candidate,(p,base,j) in zip(proposals,self.anchor):
            if p not in self.space:
                continue
            a=float(self.rates[j]+s*(1.-self.rates[j]))
            delta=(candidate.double()-base.double()).flatten(1)
            problems.append((delta,a,self.space[p]))
            rows.append((p,base))
        assert len(problems)==20
        checks=[]
        for (d,a,parts),answer,(p,base) in zip(problems,solve_all(problems),rows):
            if answer is None:
                continue
            x,lam=answer
            diagnostic=certificate(d,a,parts,x,lam)
            p.copy_(base.double()+x.view_as(p))
            # Include rounding of the FP32 model, measured against exact aD.
            actual=(p.double()-base.double()).flatten(1)
            err=actual-x
            prior=parts[0]
            checks.append(torch.cat((diagnostic,torch.stack((err.square().sum(),
                              ((actual-a*d)@prior).square().sum(),actual.square().sum())))))
        if not checks:
            return dict(count=0)
        z=torch.stack(checks).cpu().numpy()
        assert np.isfinite(z).all()
        old=z[:,4].sum()
        before,after,identity,err,_,ref,movement,step,_,rounding,action,actual=z.sum(0)
        assert movement<=ref+1.e-8*max(1.,ref)
        assert after<=before+1.e-8*max(1.,before)
        assert old<=1.e-12*max(1.,ref)
        assert err<=1.e-7*max(1.e-12,before)
        return dict(count=len(z),initial=float(before),final=float(after),identity=float(identity),
                    gap=float(err),old=float(old),radius_sq=float(ref),motion_sq=float(movement),
                    step_sq=float(step),rounding_sq=float(rounding),
                    action_sq=float(action),applied_sq=float(actual))

    @torch.no_grad()
    def commit(self,candidate,logits,measure,points):
        next_epoch=getattr(self,"n",0)+1
        saved=[p.clone() for p,_,_ in self.anchor] if self.space and next_epoch<15 else None
        diagnostic={}
        def live():
            if self.space:
                if next_epoch==15:
                    scalar=measure()
                diagnostic.update(self.adjust(self.q if saved is None else saved,0.))
                if next_epoch==15:
                    adjusted=measure()
                    # Keep all three paths at the same pre-transfer classifier.
                    onehot=torch.nn.functional.one_hot(self.labels%10,10).double()
                    weight=self.model.fc.weight[-10:].double().T
                    def error(x):
                        z=(candidate.double()-x.double())@weight
                        z=onehot.T@z/onehot.sum(0)[:,None]
                        z=z-z.mean(0,keepdim=True)
                        z=z-z.mean(1,keepdim=True)
                        return float(z.square().sum())
                    diagnostic["entry_loss"]=error(self.x)
                    diagnostic["scalar_loss"]=error(scalar)
                    diagnostic["actual_loss"]=error(adjusted)
                    return adjusted
            return measure()
        slow,log=super().commit(candidate,logits,live,points)
        del saved
        if self.space:
            log["reallocation"]=diagnostic
        if next_epoch==15:
            if self.model.fc.out_features<100:
                readings=collect(self.model,self.loader,self.labels)
                for i,z in enumerate(readings.values()):
                    if i==len(self.history):
                        self.history.append(z)
                    else:
                        self.history[i]=torch.cat([self.history[i],z],dim=1)
            log["history_bytes"]=sum(v.nbytes for v in self.history)
            self.last=log
        return slow,log

    @torch.no_grad()
    def activate(self,s,slow,measure):
        def active():
            self.last["deployed"]=self.adjust(self.q,s)
            return measure()
        return super().activate(s,slow,active)


def factory():
    history=[]
    def make(seq,model,panel,ids,base,arm):
        if model.fc.out_features==10:
            history.clear()
        if arm not in ("fidelity","shuffle","open"):
            return build(seq,arm,model,panel)
        labels=seq.lut[seq.train.y[ids]]
        return Refined(model,panel,lambda:seq.train.batches(ids),labels,history,arm)
    return make
