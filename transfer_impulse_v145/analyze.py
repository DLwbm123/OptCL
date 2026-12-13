"""Impulse sensitivity. The change induced by one action is the unit of interest."""
from statistics import mean,median
from pathlib import Path
import csv
import math
import json

out=Path("results")
cfg=json.loads(Path("lock.json").read_text())


def save(name,rows):
    with (out/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def check(d):
    assert all(math.isfinite(v) for v in d.values())
    assert d["actual"]>0 and d["target"]>0
    assert -1.000001<=d["cosine"]<=1.000001
    assert math.isclose(d["length"]*d["target"],d["actual"])
    assert math.isclose(d["projection"],d["length"]*d["cosine"],abs_tol=1.e-8)
    assert math.isclose(d["error"]**2,d["length"]**2+1-2*d["projection"],rel_tol=1.e-7,abs_tol=1.e-9)
    assert math.isclose(d["actual_error"]*d["length"],d["error"],abs_tol=1.e-10)


def run():
    assert len(list(out.glob("pair-??.json")))==9
    trace,control,scores,actions,summary=[],[],[],[],[]
    k=cfg["horizon"]
    for i in range(1,10):
        p=json.loads((out/f"pair-{i:02d}.json").read_text())
        tag={f:p[f] for f in ("i","order","seed","kind")}
        assert p["i"]==i and p["kind"]==cfg["settings"][(i-1)%3] and p["split"]=="development"
        assert [p["order"],p["seed"]]==cfg["pairs"][(i-1)//3]
        kind="language" if p["kind"]=="language" else "vision"
        assert p["steps"]==cfg["steps"][kind] and p["cut"]==cfg["cut"][kind]
        assert p["stats"]["steps"]==p["cut"] and p["stats"]["worst"]<=0
        end=p["steps"]-p["cut"]
        check(p["action"])
        actions.append(dict(**tag,**p["action"],seconds=p["seconds"],peak_mib=p["peak_mib"]))
        assert set(p["control"])=={"zero","shared","copy","live_vs_shared","fp32"}
        for name,d in p["control"].items():
            check(d)
            control.append(dict(**tag,case=name,**d))
        expected={(arm,h) for arm in ["write","joint","lump","moment"] for h in cfg["lags"]+[end]
                  if h or arm!="moment"}
        assert {(r["arm"],r["lag"]) for r in p["history"]}==expected and len(p["history"])==len(expected)
        for r in p["history"]:
            check({f:v for f,v in r.items() if f not in ("arm","lag")})
            trace.append(dict(**tag,**r,horizon=r["lag"]))
            if r["lag"]==end:
                trace[-1]["lag"]="end"
            if r["arm"]=="joint" and r["lag"]==k:
                assert math.isclose(r["actual"],p["control"]["live_vs_shared"]["actual"])
                assert math.isclose(r["target"],p["control"]["zero"]["target"])
                control.append(dict(**tag,case="live",**{f:v for f,v in r.items() if f not in ("arm","lag")}))
        start=[v for v in p["history"] if v["lag"]==0 and v["arm"]!="lump"]
        assert all(start[0][f]==start[1][f] for f in start[0] if f!="arm")
        ref=p["scores"]["none"]
        for arm in cfg["arms"]:
            a,b=p["scores"][arm]
            scores.append(dict(**tag,arm=arm,old=a["seen"],new=b["seen"],
               delta_old=a["seen"]-ref[0]["seen"],delta_new=b["seen"]-ref[1]["seen"],
               delta_old_ce=a["nll"]-ref[0]["nll"],delta_new_ce=b["nll"]-ref[1]["nll"]))
    def add(name,lag,rows):
        for kind in ["all"]+cfg["settings"]:
            rs=[r for r in rows if kind=="all" or r["kind"]==kind]
            assert len(rs)==(9 if kind=="all" else 3)
            summary.append(dict(name=name,lag=lag,kind=kind,
                   **{f:median(r[f] for r in rs) for f in
                     ("length","projection","cosine","error","actual_error","target","actual")}))
    for name in ("zero","shared","copy","live_vs_shared","fp32"):
        add(name,k,[v for v in control if v["case"]==name])
    for arm in ("joint","write","lump","moment"):
        for lag in cfg["lags"]+["end"]:
            if arm=="moment" and lag==0:
                continue
            add(arm,lag,[r for r in trace if r["lag"]==lag and r["arm"]==arm])
    add("same_state",0,actions)
    score_summary=[]
    for arm in cfg["arms"]:
        rs=[x for x in scores if x["arm"]==arm]
        score_summary.append(dict(arm=arm,**{k:mean(x[k] for x in rs) for k in
                 ("old","new","delta_old","delta_new","delta_old_ce","delta_new_ce")}))
    gate=cfg["gate"]
    d={}
    for arm in ("live","shared"):
        rs=[v for v in control if v["case"]==arm]
        c=median(x["cosine"] for x in rs)
        count=sum(x["cosine"]>=gate["min_cos"] and x["error"]<=gate["relative"] for x in rs)
        d[arm]=dict(cosine=c,count=count,passed=c>=gate["min_cos"] and count>=gate["majority"])
    def err(arm):
        return [r["error"] for r in control if r["case"]==arm]
    ratios=[x/y for x,y in zip(err("live"),err("fp32"))]
    count=sum(x>=gate["precision_ratio"] for x in ratios)
    d["precision"]=dict(ratio=median(ratios),count=count,
        sensitive=median(ratios)>=gate["precision_ratio"] and count>=gate["majority"])
    for name,rs in [("history",trace),("controls",control),("actions",actions),("medians",summary),
                    ("scores",scores),("score_means",score_summary)]:
        save(name,rs)
    (out/"decision.json").write_text(json.dumps(d,indent=2)+"\n")
    print(d)


if __name__=="__main__":
    run()
