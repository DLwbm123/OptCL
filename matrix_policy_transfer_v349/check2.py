"""Read-only replay from each matrix hand-off, limited to the first failed reporting window."""
import math
import torch
from common import plan,save,root,resources
from control import Pair,World,Trainer,make_update,count_steps,U
from simulation import Dynamics

fields=("policy_loss","value_loss","approximate_kl","ratio_outside","entropy","log_std_abs","max_loss_abs")
totals=("return","progress","action_cost","contact_cost","survival","episodes")


def numbers(names,t):
    return {k:v if math.isfinite(v) else str(v) for k,v in zip(names,t.tolist(),strict=True)}


def check(w,rule):
    net=Pair(plan["seed"])
    opt=make_update(net,rule)
    data=torch.load(root/"artifacts/state-0.pt",map_location="cuda",weights_only=True)
    net.load_state_dict(data["model"])
    opt.load_state_dict(data["optimizer"])
    if rule=="free":
        opt.param_groups[0]["penalty"]=0.
    assert opt.param_groups[0]["penalty"]==({"full":128.,"free":0.}[rule])
    w.reset(plan["frictions"][1],77701+plan["seed"]*100)
    tr=Trainer(w,net,opt,77801+plan["seed"]*100)
    rows=[]
    for j in range(1,15):
        tr.update()
        diag=numbers(fields,tr.diagnostics)
        total=numbers(totals,tr.totals)
        active=sum(s.get("coeffs") is not None for s in opt.state.values())
        assert active==(6 if rule=="full" else 0)
        assert count_steps(opt)==j*U
        bad=[k for k,v in (diag|total).items() if isinstance(v,str)]
        invalid=[k for k,p in net.named_parameters() if not torch.isfinite(p).all().item()]
        max_abs=numbers([k for k,p in net.named_parameters()],
                        torch.stack([p.detach().abs().amax() for p in net.parameters()]))
        physical=numbers(("contacts","constraints","invalid"),w.maxima)
        row=dict(batch=j,active=active,readout=diag,totals=total,bad=bad,parameters=invalid,
                 max_abs=max_abs,physical=physical)
        rows.append(row)
        print("diagnostic",rule,j,bad,invalid,diag,physical,flush=True)
        if bad or invalid or physical["invalid"]:
            break
        tr.report(1)
    return rows


def run_check():
    assert (root/"artifacts/state-0.pt").is_file()
    dst="results/diagnosis.json"
    assert not (root/dst).exists()
    w=World(Dynamics())
    events={}
    for r in ("full","free"):
        events[r]=check(w,r)
        resources()
    save(dst,dict(parent=0,stage=2,limit=14,checks=events,resources=resources()))
    print("complete",resources(),flush=True)
