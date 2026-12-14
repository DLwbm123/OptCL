import json,runpy,sys
from pathlib import Path
import torch
import math

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"transfer_competition_v160"))
import orbit
from curve import Curve,norms


def check(cfg):
    prev=json.loads((root/"transfer_repeat_v160e"/"lock.json").read_text())
    for s in ("steps","settings","block","angles","cap_degrees","allow_miss","delta_ce","power","rank","axes","max_updates"):
        assert cfg[s]==prev[s]
    if cfg.get("match"):
        assert cfg["pairs"]==prev["pairs"]
    for k in ("eps","positive_models","positive_orders","negative_tail_report_only"):
        assert cfg["gate"][k]==prev["gate"][k]
    assert set(cfg["goals"])==set(cfg["plans"])
    dev="cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(1612)
    def rnd(*sz):
        return torch.randn(*sz,device=dev,dtype=torch.float64)
    params=[rnd(5,19),rnd(34,7),rnd(17,3,3,3)]
    w=torch.cat([v.flatten() for v in params])
    entry=w*0.
    space=orbit.Orbit(params,w,cfg["block"])
    def unit(v):
        return v/norms(v).clamp_min(1.e-20)
    steps=[(unit(space.pullback(rnd(len(w)))),a) for a in [5.,2.5,2.5]]
    curve=Curve(params,entry,w,steps,cfg["block"])
    g=rnd(len(w))
    y=curve.pullback(g)
    d=unit(y)
    assert (d*curve.base).sum((1,2)).abs().max()<1.e-9
    h=1.e-4
    def end(phi):
        return list(curve.path(d,phi))[-1][0]
    assert torch.equal(end(0),curve.end.detach())
    pred=-(y*d).sum()
    finite=g@(end(h)-end(-h))/(2.*math.radians(h))
    torch.testing.assert_close(finite,pred,rtol=1.e-7,atol=1.e-7)
    e=0.
    for phi in cfg["tilts"]:
        after=end(phi)
        for raw,x in zip(params,after.split(space.lengths)):
            ori=torch.linalg.svdvals(raw.flatten(1))
            diff=(ori-torch.linalg.svdvals(x.view(len(raw),-1))).norm()/ori.norm()
            e=max(e,float(diff))
    assert e<1.e-10
    print("gradient error",float(abs(pred-finite)),"max relative singular value error",e)
    if dev=="cuda":
        runpy.run_path("train.py")
    print("verified")


if __name__=="__main__":
    check(json.loads(Path("lock.json").read_text()))
