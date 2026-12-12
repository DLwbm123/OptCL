"""One diagnostic repeat of a failed ablation. Preserve finite clipping exactly."""
from pathlib import Path
import torch
from torch import nn
from response_optimizer.cifar import record

original=nn.utils.clip_grad_norm_
count=0
events=[]


def diagnostic(parameters,max_norm,**kwargs):
    global count
    count+=1
    ps=list(parameters)
    try:
        return original(ps,max_norm,**kwargs)
    except RuntimeError as error:
        if "non-finite" not in str(error):
            raise
        assert kwargs=={"error_if_nonfinite":True} and max_norm==1.
        vals=[p.grad for p in ps if p.grad is not None]
        norms=torch.stack([g.double().norm() for g in vals])
        invalid=(~torch.isfinite(norms)).nonzero().flatten().tolist()
        scale=norms.norm()
        event=dict(step=count,task=(count-1)//540+1,epoch=(count-1)%540//36+1,
                   batch=(count-1)%36+1,nonfinite_indices=invalid,
                   norm64=None if invalid else float(scale))
        events.append(event)
        record("recovery.json",dict(events=events))
        print("recovery",event,flush=True)
        if invalid:
            raise
        assert torch.isfinite(scale) and scale>1.
        with torch.no_grad():
            for g in vals:
                g.copy_(g.double()/(scale+1.e-6))
        return scale


def install():
    nn.utils.clip_grad_norm_=diagnostic
