"""Reproduce write-back, first correction and restart behaviour on one device."""
import copy
import json
import sys
from pathlib import Path
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_probe_v364.optimizer import WindowStep, gram_error

torch.set_num_threads(1)
torch.cuda.set_per_process_memory_fraction(.1)
torch.backends.cuda.matmul.allow_tf32=False
torch.use_deterministic_algorithms(True)
torch.manual_seed(18042)
shapes = [(12,64),(12,64),(44,12),(7,64),(1,128),(12,)]
initial = [torch.randn(*shape,device="cuda") for shape in shapes]
stream = [[torch.randn_like(p) for p in initial] for i in range(85)]


def clone(seq):
    return [torch.nn.Parameter(x.detach().clone()) for x in seq]


def diff(a,b):
    return float(torch.stack([(x-y).abs().max() for x,y in zip(a,b)]).max())


@torch.no_grad()
def check(factory):
    params, control = clone(initial),clone(initial)
    opt, off = factory(params),factory(control,strength=0.)
    def step(optimizer, tensors, gradients):
        for p,g in zip(tensors,gradients):
            p.grad = g
        optimizer.step()
    for tick,grad in enumerate(stream,1):
        step(opt,params,grad)
        if tick<=45:
            step(off,control,grad)
        if tick==44:
            before=diff(params,control)
        if tick==45:
            after=diff(params,control)
            snap=clone(params)
        if tick==53:
            resumed=clone(params)
            restored=factory(resumed)
            restored.load_state_dict(copy.deepcopy(opt.state_dict()))
        if tick>53:
            step(restored,resumed,grad)
        if tick==84:
            zero={}
            for tag in ("lr","gradient"):
                test=clone(params)
                tmp=factory(test)
                tmp.load_state_dict(copy.deepcopy(opt.state_dict()))
                if tag=="lr":
                    tmp.param_groups[0]["lr"]=0.
                    g=stream[-1]
                else:
                    g=[torch.zeros_like(p) for p in params]
                step(tmp,test,g)
                zero[tag]=diff(params,test)
    return dict(before=before,first=after,resume_error=diff(params,resumed),
                gram_error=gram_error(opt),frozen=zero),snap,params

out={}
if (here/"candidate.py").exists():
    from candidate import EvidenceFast
    out["external"],ext45,ext85=check(EvidenceFast)
out["window"],snap,end=check(WindowStep)
if "external" in out:
    out.update(delta45=diff(ext45,snap),delta85=diff(ext85,end))
print(json.dumps(out,allow_nan=False),flush=True)
row=out["window"]
assert row["before"]==0 and row["first"]>0 and row["resume_error"]<1e-5
assert max(row["frozen"].values())==0 and row["gram_error"]<1e-3
path=here/"results/math.json"
path.write_text(json.dumps(out,allow_nan=False,indent=2)+"\n")
