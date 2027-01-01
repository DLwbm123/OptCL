"""Require exact agreement with the frozen candidate and certify the matched-step control."""
import copy,json,sys
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
import torch
from matrix_balanced_v375.optimizer import make,matched
from matrix_balanced_v375.study import validate
from matrix_balanced_v375.response_adam import ResponseAdam
from matrix_probe_v364.optimizer import gram_error

assert __debug__ and torch.cuda.device_count()==1
torch.cuda.set_per_process_memory_fraction(.1)
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.use_deterministic_algorithms(True)
torch.manual_seed(15337)


@torch.no_grad()
def check(p):
    w=torch.randn(128,13,32,device="cuda",dtype=torch.double)
    r=torch.randn_like(w)
    x=torch.randn_like(w)
    g=torch.randn_like(w)
    g[:8]=0
    r[8:16]=g[8:16]
    r[16:24]=0
    out,diag=matched(w,w+r,w+x,g)
    err=max(float(diag[0]/diag[1]),float(diag[2]/diag[3]))
    assert err<1.e-10 and diag[-2]>=16
    assert ((out-w-r).norm(dim=(1,2))<=(x-r).norm(dim=(1,2))+1.e-11).all()
    start=[torch.randn(*shape,device="cuda")*.08 for shape in ((10,65),(11,),(10,65),(5,3,3,3))]
    def clone(xs=start):
        return [torch.nn.Parameter(x.clone())for x in xs]
    names=[p["primary"],"placebo","reset","sign","matched"]
    groups={a:clone()for a in names}
    opt={a:make(groups[a],a,p)for a in names}
    def distance(a,b):
        return max(float((x-y).abs().max())for x,y in zip(groups[a],groups[b],strict=True))
    names.append("portable")
    groups["portable"]=clone()
    opt["portable"]=ResponseAdam(groups["portable"],lr=p["lr_adam"])
    drive=[torch.randn_like(x)for x in start]
    for i in range(120):
        g=[(x+torch.randn_like(x)*.02)*((-500. if j==0 else -.02)if i>=50 else 1.)
           for j,x in enumerate(drive)]
        for arm in names:
            for q,v in zip(groups[arm],g,strict=True):
                q.grad=v
            opt[arm].step()
        if i==56:
            groups["resume"]=clone(groups[p["primary"]])
            opt["resume"]=make(groups["resume"],p["primary"],p)
            opt["resume"].load_state_dict(copy.deepcopy(opt[p["primary"]].state_dict()))
            names.append("resume")
            groups["reloaded"]=clone(groups["portable"])
            opt["reloaded"]=ResponseAdam(groups["reloaded"])
            opt["reloaded"].load_state_dict(copy.deepcopy(opt["portable"].state_dict()))
            names.append("reloaded")
    exact=distance(p["primary"],"placebo")
    restore=distance(p["primary"],"resume")
    portable=distance(p["primary"],"portable")
    reloaded=distance(p["primary"],"reloaded")
    assert exact==restore==portable==reloaded==0
    diffs={k:distance(p["primary"],k)for k in ("reset","sign","matched")}
    assert min(diffs.values())>0
    audit=opt["matched"].report()
    assert max(audit["length"],audit["slope"])<.001
    assert audit["active"]>0 and max(gram_error(x)for x in opt.values())<1e-3
    return dict(error=err,identity=exact,resume=restore,portable=portable,reloaded=reloaded,differences=diffs,audit=audit,steps=120)


data=check(validate())
print(data,flush=True)
(here/"results/math.json").write_text(json.dumps(data,allow_nan=False)+"\n")
