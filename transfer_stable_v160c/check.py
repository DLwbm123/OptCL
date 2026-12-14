"""Verify stability weights, bounds under redistribution, and composition on odd shapes."""
import json
import runpy
import sys
from pathlib import Path
import torch
from trust import radius,reliability,solve

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"transfer_competition_v160"))
from orbit import Orbit,common


def checks():
    cfg=json.loads(Path("lock.json").read_text())
    original=json.loads((root/cfg["match"]/"lock.json").read_text())
    for k in ("pairs","settings","reference","hold_per_class","cohorts","angles","steps",
              "allow_miss","delta_ce","axes","rank","power","block","lanes","reuse"):
        assert original.get(k)==cfg.get(k)
    assert cfg["goals"]["bridge"]==original["goals"]["bridge"]==cfg["goals"]["stable"]
    assert cfg["angles"][0]==cfg["cap_degrees"]
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(712)
    def rnd(*shape):
        return torch.randn(*shape,dtype=torch.float64,device=device)
    x=rnd(6,5,5)
    assert torch.allclose(reliability(x,x),x.new_ones(6))
    for y in (-x,torch.zeros_like(x)):
        assert not reliability(x,y).any()
    mixed=reliability(x,rnd(6,5,5))
    alt=radius(mixed,[2,4],"shuffle",41)
    eq=radius(mixed,[2,4],"rms",41)
    for v,w,u in zip(mixed.split([2,4]),alt.split([2,4]),eq.split([2,4])):
        assert torch.equal(v.sort().values,w.sort().values)
        assert torch.allclose(v.norm(),u.norm())
    params=[rnd(7,21),rnd(17,31),rnd(8,4,3,3)]
    drift=torch.cat([p.flatten() for p in params])
    peak=0.
    for angle in [5.,2.5,2.5]:
        space=Orbit(params,drift,16)
        terms=dict(a=0,b=1,c=2)
        sides=[{k:space.pullback(rnd(len(drift))) for k in terms} for _ in range(2)]
        all_g={k:(sides[0][k]+sides[1][k])/2 for k in terms}
        all_g["pressure"]=space.pullback(rnd(len(drift)))
        for mode in ("plain","rms","shuffle","stable"):
            k,cert,meta=solve(all_g,sides,list(all_g),space.counts,mode,41,common)
            assert meta["min_gain"]>=-1.e-8 and cert["gap"]<1.e-5
            assert all(float((k*v).sum())>=-1.e-7 for v in all_g.values())
        delta,ortho=space.change(k,angle)
        drift+=delta
        for v,p in zip(drift.split(space.lengths),params):
            before=torch.linalg.svdvals(p.flatten(1))
            after=torch.linalg.svdvals(v.reshape(len(p),-1))
            peak=max(peak,float((before-after).norm()/before.norm()))
    assert peak<1.e-10
    print("max_relative_svd",peak)


if __name__=="__main__":
    checks()
