"""Recompute accuracy partitions, matched replay counts and actual-step statistics."""
import csv
import json
import math
from pathlib import Path
from statistics import mean


here=Path(__file__).resolve().parent
out=here/"results"
read=lambda p:json.loads(p.read_text())
rules=("reference","path","base")
measures=("full","within","cross","current","old","future")


def save(name,rows):
    with (out/f"{name}.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k:round(v,7) if isinstance(v,float) else v for k,v in row.items()})


def scores(grid):
    n=grid["n"]
    assert n==1000 and 0<=grid["hits"]<=grid["within"]<=n
    assert grid["cross"]==grid["within"]-grid["hits"]==sum(grid["lost_to"])
    assert grid["cross"]==grid["current"]+grid["old"]+grid["future"]
    return {k:100*grid["hits" if k=="full" else k]/n for k in measures}


def work(probes):
    ok=[v for v in probes if v["old_samples"]>0 and v["old_cos"] is not None]
    assert ok and all(abs(t[k])<1.0001 for t in ok for k in ["gradient_cos","new_cos","old_cos"])
    pct=lambda test:100*mean(test(t) for t in ok)
    return dict(calls=len(probes),used=len(ok),old_down=pct(lambda t:t["old_descent"]>0),
                new_down=pct(lambda t:t["new_descent"]>0),
                both_down=pct(lambda t:t["old_descent"]>0 and t["new_descent"]>0),
                conflict=pct(lambda t:t["gradient_cos"]<0),
                **{k:mean(z[k] for z in ok) for k in ("old_cos","new_cos","gradient_cos","norm")})


def mean_of(rows,keys):
    return {k:mean(z[k] for z in rows) for k in keys}


def analyze():
    plan=read(here/"plan.json")
    assert plan["frozen"] and len(plan["jobs"])==6
    data=[read(out/f"run-{i}.json") for i in range(6)]
    seeds=sorted({s for s,r in plan["jobs"]})
    assert len(seeds)==2
    assert set(map(tuple,plan["jobs"]))=={(s,r) for s in seeds for r in rules}
    cells=[]
    directions=[]
    runs=[]
    replay=[]
    checkpoints={}
    for idx,((seed,rule),record) in enumerate(zip(plan["jobs"],data,strict=True)):
        assert record["rule"]==rule and record["gpu"]==5
        assert record["job"]==[1,3,0,seed,int(rule!="reference")]
        assert record["info"]==dict(train=[9000]*5,tests=[1000]*5,sequence=[[2*j,2*j+1] for j in range(5)])
        assert len(record["stages"])==5
        label=dict(seed=seed,rule=rule)
        acc={}
        count=[]
        for t,s in enumerate(record["stages"],1):
            assert s["stage"]==t and s["steps"]==1420 and s["epochs"]==20
            assert len(s["grid"])==len(s["all"])==t
            assert sum(s["replayed"])==(0 if t==1 else 1420*16)
            assert sum(s["stored_groups"])==200
            assert not any(s["replayed"][t:]+s["stored_groups"][t:])
            if rule!="reference":
                q=s["checks"]
                assert q["steps"]==1420 and q["stored"]==22 and q["added"]==0
                assert max(q["errors"]+[q["signature"]])<1e-4
                assert ("activity" in q)==(rule=="path" and t>1)
            for i,z in enumerate(s["grid"],1):
                assert z["task"]==i
                sc=acc[t,i]=scores(z)
                assert abs(sc["full"]-s["all"][i-1]*100)<1e-5
                assert z["lost_to"][t-1]==z["current"] and sum(z["lost_to"][:t-1])==z["old"]
                cells.append(dict(**label,stage=t,task=i,**sc,
                                  **{f"to_{k}":v/10 for k,v in enumerate(z["lost_to"],1)}))
            for j,(a,b) in enumerate(zip(s["replayed"],s["stored_groups"],strict=True),1):
                replay.append(dict(**label,stage=t,source=j,draws=a,at_exit=b))
            count.append([s["replayed"],s["stored_groups"],[v["old_samples"] for v in s["observations"]]])
            assert [z["step"]-1 for z in s["observations"]]==(plan["probes"] if t>1 else [])
            for z in s["observations"]:
                for k in ("all","matrices"):
                    directions.append(dict(**label,stage=t,scope=k,step=z["step"],
                                           old_samples=z["old_samples"],**z[k]))
        checkpoints[seed,rule]=(count,acc[1,1])
        old=mean_of([acc[5,i] for i in range(1,5)],measures)
        follow=mean_of([acc[i+1,i] for i in range(1,5)],measures)
        first=mean_of([acc[i,i] for i in range(1,5)],measures)
        af=mean(max(acc[j,i]["full"] for j in range(i,6))-acc[5,i]["full"] for i in range(1,5))
        last=acc[5,5]["full"]
        ap=mean(acc[5,i]["full"] for i in range(1,6))
        assert abs(ap-record["metrics"]["cl/avg_acc"]*100)<1e-5
        runs.append(dict(**label,ap=ap,last=last,learn=mean(acc[i,i]["full"] for i in range(1,6)),
                         af_old_endpoints=af,first=first["full"],next=follow["full"],
                         next_within=follow["within"],next_cross=follow["cross"],next_current=follow["current"],
                         **old))
    for s in seeds:
        counts=[checkpoints[s,r][0] for r in rules]
        assert counts[0]==counts[1]==counts[2],"different replay coverage"
        assert checkpoints[s,"path"][1]==checkpoints[s,"base"][1],"first task mismatch"
    assert len(directions)==6*4*23*2
    activity=[]
    for s in seeds:
        for r in rules:
            for scope in ("all","matrices"):
                part=[q for q in directions if q["seed"]==s and q["rule"]==r and q["scope"]==scope]
                for name,group in [("all",part),("first_32",[p for p in part if p["step"]<=32]),
                                   ("later",[p for p in part if p["step"]>32])]:
                    activity.append(dict(seed=s,rule=r,scope=scope,window=name,**work(group)))
    metrics=list(runs[0])[2:]
    summary=[dict(rule=r,**mean_of([z for z in runs if z["rule"]==r],metrics)) for r in rules]
    delta=[]
    for s in seeds:
        rows={z["rule"]:z for z in runs if z["seed"]==s}
        for a,b in [("path","reference"),("base","reference"),("path","base")]:
            d={k:rows[a][k]-rows[b][k] for k in metrics}
            assert abs(d["full"]-d["within"]+d["cross"])<1e-7
            assert abs(5*d["ap"]-4*d["full"]-d["last"])<1e-7
            delta.append(dict(seed=s,method=a,other=b,**d))
    for v in runs+activity:
        assert all(math.isfinite(x) for x in v.values() if isinstance(x,float))
    for name,r in [("tasks",cells),("runs",runs),("summary",summary),("contrasts",delta),
                   ("replay",replay),("probes",directions),("activity",activity)]:
        save(name,r)
    print("verified",len(data),"runs",len(cells),"task cells",len(directions)//2,"probed updates")
    for r in summary:
        print(r["rule"],*(f"{k}={r[k]:.3f}" for k in ["ap","full","within","cross","current","last","learn"]))


if __name__=="__main__":
    analyze()
