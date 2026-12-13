"""Inspect completed development runs only, include the full controls and both changes in readout."""
from pathlib import Path
import csv
import math
from statistics import mean,median
import json
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from cifar100_geometry_v94.analyze import read,readall,keys,interval


def inspect(data,cfg):
    checks=[]
    cache={}
    for order,seed in cfg["pairs"]:
        for name in cfg["arms"]:
            r=read(data/f"{seed}-{name}.json")
            if name in ("adam","frozen"):
                assert all(not s["checks"] for s in r["stages"])
                continue
            ref="offline" if name in ("offline","profiled") else "dual"
            x=read(data/f"{seed}-{ref}.json")
            assert all(tri[0]==x["matrices"][h][0] for h,tri in r["matrices"].items())
            assert r["stages"][0]["checks"]==x["stages"][0]["checks"]
            assert {k:v for k,v in r["stages"][1]["checks"][0].items() if k!="state"}==x["stages"][1]["checks"][0]
            if name in ("dual","offline"):
                continue
            for i,s in enumerate(r["stages"]):
                assert len(s["checks"])==cfg["epochs"]
                for j,row in enumerate(s["checks"]):
                    if ref=="dual":
                        assert row["kkt"]<1.e-6
                    else:
                        assert row["a"]==x["stages"][i]["checks"][j]["a"]
                    if not i or j+1==cfg["epochs"]:
                        assert "state" not in row
                        continue
                    assert len(row["state"])==3
                    for k,q in enumerate(row["state"]):
                        assert all(math.isfinite(v) for v in q.values())
                        assert q["step"]==(j+1)*36 and q["fraction"]==row["a"][k]
                        checks.append(dict(arm=name,order=order,seed=seed,task=i+1,epoch=j+1,block=k,**q))
    types=("project","profiled","scale","select","distance","reset")
    for name in types:
        rows=[r for r in checks if r["arm"]==name]
        assert len(rows)==len(cfg["pairs"])*9*14*3
        def s(k):
            return math.fsum(r[k] for r in rows)
        def high(k):
            return max(r[k] for r in rows)
        ok=high("write_error")<1.e-5 and high("cost_error")<1.e-5
        if name in ("project","profiled","select","scale"):
            ok=ok and high("cap_error")<1.e-5
        if name in ("project","profiled","select"):
            ok=ok and high("unchanged_error")==0 and all(
                r["cost"]<=r["selective"]+1.e-5*r["energy"] for r in rows)
        if name=="reset":
            ok=ok and s("used")==0
        cache[name]=dict(entries=len(rows),valid=ok,cap_max=high("cap_error"),write_max=high("write_error"),
                         target_cost_error=high("cost_error"),upper_ratio=s("used")/s("upper"),
                         relative_cost=s("cost")/s("energy"),fraction_selective=s("cost")/s("selective"))
    with (data/"state.csv").open("w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=checks[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(checks)
    return cache


def analyze(root):
    cfg=read(root/"lock.json")
    data=root/"results"
    assert cfg==read(data/"lock.json") and cfg["frozen"]
    assert {p.name for p in data.glob("??????-*.json")}=={f"{s}-{a}.json" for _,s in cfg["pairs"] for a in cfg["arms"]}
    scores,_=readall(root,cfg)
    stats=inspect(data,cfg)
    def diff(a,b):
        def contrast(key):
            xs=[x[key]-y[key] for x,y in zip(scores[a],scores[b])]
            return dict(mean_ci=interval(xs),pos=sum(z>0. for z in xs),values=xs)
        return {k:contrast(k) for k in keys}
    pairs={k:diff("project/within",k) for k in scores if k!="project/within"}
    for h in ("raw","linear"):
        for arm in ("dual","adam","offline"):
            pairs[h+" vs "+arm]=diff("project/"+h,arm+"/"+h)
    pairs["profiled vs offline"]=diff("profiled/within","offline/within")
    def val(key,k="acc",i=0):
        return pairs[key][k]["mean_ci"][i]
    def same(k):
        return val("dual/within",k)
    accurate=(same("acc")>=.5 and same("aaa")>0 and min(same("last"),same("plasticity"))>=-1.)
    learning=(min(same("acc"),same("aaa"))>=-.3 and same("last")>=2. and same("plasticity")>=.5)
    matched=min(val("raw vs dual"),val("linear vs dual"))>=-.5
    baseline=(val("adam/raw")>=2. and val("adam/raw","old")>=2. and val("adam/raw","aaa")>0
              and min(val("adam/raw","last"),val("adam/raw","plasticity"))>=-1.
              and val("frozen/within")>=2. and val("frozen/within","aaa")>0)
    control={a:all(val(a+"/within",k)>0. for k in ("acc","aaa"))
             for a in ("select","scale","reset","distance","profiled","offline")}
    valid=all(v["valid"] for v in stats.values()) and stats["project"]["fraction_selective"]<=.95
    passes=valid and (accurate or learning) and matched and baseline and control["select"] and control["distance"]
    if cfg["confirm"]:
        passes=passes and ((cfg["accurate"] and accurate and val("dual/within","acc",1)>0.)
                            or (cfg["learning"] and learning and val("dual/within","last",1)>0.))
    cost={}
    for a in cfg["arms"]:
        items=[read(data/f"{seed}-{a}.json")["stages"] for _,seed in cfg["pairs"]]
        cost[a]=dict(seconds=median(sum(s["train"] for s in run) for run in items),
                     peak_mib=max(s["peak"] for run in items for s in run)/2**20)
    decision=dict(numerical=valid,accurate=accurate,learning=learning,safety=matched,
                  references=baseline,controls=control,qualifies=passes)
    for key,obj in (("decision",decision),("geometry",stats),("cost",cost),("paired",pairs)):
        (data/(key+".json")).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    print(decision,stats["project"])


if __name__=="__main__":
    analyze(HERE)
