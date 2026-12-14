"""Small differentiable checks independent of development examples."""
from pathlib import Path
import json,runpy,sys
import torch
from solver import odds,regret,select,normalize,CORE

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"transfer_competition_v160"))
from orbit import common,skew
from torch.nn import functional as F


def checks(cfg):
    prev=json.loads((root/cfg["match"]/"lock.json").read_text())
    for k in ("steps","pairs","cohorts","lanes","block","angles","cap_degrees","max_updates",
              "axes","rank","power","allow_miss","delta_ce","reference"):
        assert cfg[k]==prev[k]
    assert set(cfg["goals"])==set(cfg["plans"])
    for k in ("eps","positive_models","positive_orders","negative_tail_report_only"):
        assert cfg["gate"][k]==prev["gate"][k]
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(161)
    def rand(*s):
        return torch.randn(*s,device=device,dtype=torch.float64)
    for d,c in ((20,10),(151936,15)):
        idx=torch.randperm(d,device=device)[:c]
        y=idx[:4]
        z=rand(4,d).requires_grad_()
        u=regret(z,y,idx)
        torch.testing.assert_close(u[:,0],F.cross_entropy(z[:,idx],torch.arange(4,device=device),reduction="none"))
        torch.testing.assert_close(odds(z+3,y,idx),odds(z,y,idx))
        ref=odds(z.detach(),y,idx)
        actual=regret(z,y,idx,ref)
        torch.testing.assert_close(actual,torch.log(torch.full_like(actual,2.)))
        g=torch.autograd.grad(actual.sum(),z)[0]
        assert torch.isfinite(g).all() and g.sum(1).abs().max()<1.e-10
    n=0
    worst=0.
    for _ in range(12):
        terms={s:skew(rand(17,8,8)) for s in cfg["goals"]["reserve"]}
        pilot=common({s:terms[s] for s in CORE})
        k,proof,meta=select(terms,"reserve",pilot,common,cfg)
        a,_=normalize(terms)
        x=(a*k).flatten(1).sum(1)
        base=(a*pilot[0]).flatten(1).sum(1)
        assert min(x[:2]-base[:2])>=-cfg["cert_tolerance"]
        if not meta["fallback"]:
            n+=1
            assert float(x[2:].min())>=float(base[2:].min())-cfg["dual_tolerance"]
            assert abs(float(x[2:].min())-proof["lower"])<1.e-9
            worst=max(worst,abs(proof["gap"]))
        assert k.flatten(1).norm(dim=1).max()<=1.+1.e-8
    assert n>=11
    terms["probe_in"]=-terms["pressure"]
    k,_,meta=select(terms,"reserve",pilot,common,cfg)
    assert meta["fallback"] and torch.equal(k,pilot[0])
    print("conditional solves",n,"gap",worst)
    print(runpy.run_path(str(root/"transfer_competition_v160"/"check.py"))["check"](device))
    if device=="cuda":
        runpy.run_path("train.py")
    print("verified")


if __name__=="__main__":
    checks(json.loads(Path("lock.json").read_text()))
