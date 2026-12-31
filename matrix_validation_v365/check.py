"""Test the timestamp of the reset control with deterministic GPU gradients."""
import json
import sys
from pathlib import Path

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
import torch
from matrix_validation_v365.controls import make

assert __debug__ and torch.cuda.device_count()==1
torch.cuda.set_per_process_memory_fraction(.1)
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.use_deterministic_algorithms(True)
torch.manual_seed(18045)
initial=[torch.randn(*shape,device="cuda") for shape in [(12,64),(12,64),(35,12),(7,64),(1,128),(12,)]]
plan=json.loads((here/"plan.json").read_text())
arms=("window","reset","none")
p={a:[torch.nn.Parameter(t.clone()) for t in initial] for a in arms}
opts={a:make(p[a],a,plan) for a in arms}


def delta(a,b):
    return torch.stack([(x-y).abs().max() for x,y in zip(p[a],p[b])]).max().item()


@torch.no_grad()
def check():
    rows={}
    snapshot=None
    for t in range(1,86):
        g=[torch.randn_like(v) for v in initial]
        for a in arms:
            for v,d in zip(p[a],g):
                v.grad=d
            opts[a].step()
        if t in (44,45,60,64,65,85):
            rows[str(t)] = dict(reset=delta("window","reset"),none=delta("window","none"))
        if t==40:
            snapshot=[torch.stack([z.clone() for z in ps]) for ps,_ in opts["reset"].layout]
        if t==60:
            errs=[]
            for (ps,_),w in zip(opts["reset"].layout,snapshot):
                s=opts["reset"].state[ps[0]]
                errs.append((s["target"] - w @ s["basis"]).abs().max())
            err=torch.stack(errs).max().item()
            assert err < 1e-4,err
            rows["entry_error"]=err
    assert rows["44"]["none"]==0 < rows["45"]["none"]
    assert rows["64"]["reset"]==0 < rows["65"]["reset"]
    return rows


out=check()
print(out,flush=True)
(here/"results/math.json").write_text(json.dumps(out,allow_nan=False,indent=2)+"\n")
