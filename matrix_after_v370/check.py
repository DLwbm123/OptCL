"""Check entry timestamps for the exact fresh control, plus correction removal."""
import json,sys
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
import torch
from matrix_after_v370.optimizer import make,turn_off

assert __debug__ and torch.cuda.device_count()==1
torch.cuda.set_per_process_memory_fraction(.1)
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.use_deterministic_algorithms(True)
torch.manual_seed(18058)
plan=json.loads((here/"plan.json").read_text())


@torch.no_grad()
def check():
    initial=[.1*torch.randn(*shape,device="cuda") for shape in [(12,64),(12,64),(35,12),(7,64),(12,)]]
    arms=("window","stop","fresh_reset","fresh1")
    params={a:[torch.nn.Parameter(t.clone()) for t in initial] for a in arms}
    opts={a:make(params[a],a,plan) for a in arms}
    def diff(a,b):
        return torch.stack([(x-y).abs().max()for x,y in zip(params[a],params[b],strict=True)]).max().item()
    fresh=[]
    stop=[]
    for t in range(1,86):
        g=[torch.randn_like(v) for v in initial]
        for a in arms:
            for v,d in zip(params[a],g,strict=True):
                v.grad=d
            opts[a].step()
        if t==40:
            snapshot=[p.clone() for p in params["fresh_reset"]]
        if t==60:
            opt=opts["fresh_reset"]
            err=max((q@opt.state[p]["q"]-opt.state[p]["target"]).abs().max().item()
                    for p,q in zip(params["fresh_reset"],snapshot,strict=True)if p.ndim>=2)
        if t==55:
            turn_off(opts["stop"])
        if diff("window","stop")>0:
            stop.append(t)
        if diff("fresh_reset","fresh1")>0:
            fresh.append(t)
    assert err<1e-4,err
    assert min(fresh)==61 and min(stop)==60
    return dict(first_fresh=min(fresh),first_stop=min(stop),entry_error=err)


result=check()
print(result,flush=True)
(here/"results/math.json").write_text(json.dumps(result)+"\n")
