"""Check per-step controls and compute paired development differences."""
import json,csv
from pathlib import Path
from statistics import mean
from math import isfinite

out=Path("results")
cfg=json.loads(Path("lock.json").read_text())
eps=1e-8


def save(name,rows):
    with (out/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def score(z):
    o,n=z
    return dict(old=o["seen"],new=n["seen"],old_ce=o["nll"],new_ce=n["nll"],
                within=o["within"],new_within=n["within"])


def analyze():
    paired,timing,audit,rotation=[],[],[],[]
    assert len(list(out.glob("pair-??.json")))==6
    for i in range(1,7):
        p=json.loads((out/f"pair-{i:02d}.json").read_text())
        kind=p["kind"]
        assert p["i"]==i and kind==cfg["settings"][(i-1)%3] and p["split"]=="development"
        assert [p["order"],p["seed"]]==cfg["pairs"][(i-1)//3]
        text=kind=="language"
        steps=cfg["steps"]["language" if text else "vision"]
        assert p["fit"]==(960 if text else 4200)
        branches=p["branches"]
        assert set(branches)==set(cfg["variants"])
        base=score(branches["base"]["scores"])
        initial=p["initial"]["seen"]
        for arm in cfg["variants"]:
            b=branches[arm]
            key=dict(i=i,kind=kind,order=p["order"],seed=p["seed"],arm=arm)
            actual=score(b["scores"])
            assert all(map(isfinite,actual.values())) and b["steps"]==steps
            paired.append(dict(**key,initial=initial,**actual,forget=initial-actual["old"],
                **{"delta_"+k:actual[k]-v for k,v in base.items()}))
            timing.append(dict(**key,seconds=b["seconds"],mib=b["mib"],steps=steps,
                               relative=b["seconds"]/branches["base"]["seconds"]))
            m=b["metrics"]
            if arm=="base":
                assert m is None and not b["audit"]
                continue
            assert m["steps"]==steps and 0<=m["changed"]<=steps-m["rejected"]<=steps
            assert 0<=m["share"]<=1 and m["relative"]>=0 and m["rounding"]>=0
            if arm!="free":
                assert m["worst"]<=0 and m["new_change"]<=0
            if arm!="random":
                assert m["proxy_change"]<=0
            assert [v["index"] for v in b["audit"]]==[1,round(steps/2),steps]
            rotation.append(dict(**key,**m))
            for t in b["audit"]:
                assert all(map(isfinite,t.values()))
                if arm!="free":
                    assert t["linear"]<=0
                audit.append(dict(**key,**t,difference=t["post"]-t["pre"]))
    gate=cfg["gate"]
    summary=[]
    for kind in cfg["settings"]+["all"]:
        for arm in cfg["variants"]:
            xs=[p for p in paired if p["arm"]==arm and (kind=="all" or kind==p["kind"])]
            s={k:mean(x[k] for x in xs) for k in ("old","new","delta_old","delta_new","delta_within",
                                                 "delta_new_within","delta_old_ce","delta_new_ce")}
            summary.append(dict(kind=kind,arm=arm,n=len(xs),**s,
                wins=sum(x["delta_old"]>eps for x in xs),worst=min(x["delta_new"] for x in xs),
                drops=sum(x["delta_new"]<-gate["cost"]-eps for x in xs)))
    allrows={r["arm"]:r for r in summary if r["kind"]=="all"}
    a=allrows["step"]
    checks=dict(per_model=all(r["delta_old"]>=gate["old"]-eps for r in summary
                              if r["arm"]=="step" and r["kind"]!="all"),
                wins=a["wins"]>=gate["min_wins"],no_large_drop=a["drops"]==0,
                above_random=a["old"]>allrows["random"]["old"]+eps)
    stats={}
    for arm in cfg["variants"][1:]:
        xs=[t for t in rotation if t["arm"]==arm]
        obs=[r["difference"] for r in audit if r["arm"]==arm]
        stats[arm]=dict(steps=sum(r["steps"] for r in xs),changed=sum(r["changed"] for r in xs),
             rejected=sum(r["rejected"] for r in xs),max_linear=max(r["worst"] for r in xs),
             observed_increase=sum(x>eps for x in obs),observed_decrease=sum(x< -eps for x in obs),
             max_change=max(obs),mean_change=mean(obs),
             time_ratio=mean(t["relative"] for t in timing if t["arm"]==arm))
    d=dict(checks=checks,advance=all(checks.values()),stats=stats)
    print(d)
    for k,rows in (("paired",paired),("summary",summary),("costs",timing),("steps",rotation),("audit",audit)):
        save(k,rows)
    (out/"decision.json").write_text(json.dumps(d,indent=2)+"\n")


if __name__=="__main__":
    analyze()
