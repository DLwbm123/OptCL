"""Check the actual write, the unrelated Adam accumulators, and the matched controls."""
import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path.cwd().parent))
from response_optimizer.state import revise
from response_optimizer.carryover import join


def example(mode,dtype):
    torch.manual_seed(184)
    pars=[torch.nn.Parameter(torch.randn(k,32,dtype=dtype)) for k in (31,29,23,17,9,8,5)]
    opt=torch.optim.Adam(pars,lr=2.5e-5,foreach=True)
    groups=[pars[:3],pars[3:5],[pars[5]]]
    for j in range(36):
        for p in pars:
            p.grad=torch.randn_like(p)
        opt.step()
    m=[opt.state[p]["exp_avg"].clone() for p in pars]
    v=[opt.state[p]["exp_avg_sq"].clone() for p in pars]
    proposal=[join(g).detach() for g in groups]
    for p in pars[:-1]:
        with torch.no_grad():
            p.add_(torch.randn_like(p),alpha=.001)
    backup=[p.detach().clone() for p in pars]
    r=revise(opt,groups,proposal,[0.,.3,1.],mode)
    for k,z in enumerate(r):
        assert z["write_error"]<1.e-5 and z["cost_error"]<1.e-5
        if mode in ("project","select","scale"):
            assert z["cap_error"]<1.e-5
        if mode in ("project","select"):
            assert z["unchanged_error"]==0
        if mode=="reset":
            assert z["used"]==0.
    for k,p in enumerate(pars):
        assert torch.equal(p,backup[k])
        assert torch.equal(opt.state[p]["exp_avg_sq"],v[k]) and int(opt.state[p]["step"])==36
        if k==6 or (k==5 and mode!="reset"):
            assert torch.equal(opt.state[p]["exp_avg"],m[k])
    return r


if __name__=="__main__":
    torch.set_num_threads(1)
    for dt in (torch.float32,torch.float64):
        data={mode:example(mode,dt)[1] for mode in ("project","select","scale","distance","reset")}
        q=data["project"]
        assert q["cost"]<data["select"]["cost"]<data["scale"]["cost"]
        assert abs(q["cost"]-data["distance"]["cost"])<1.e-5*q["energy"]
    print("ten matched state updates passed")
