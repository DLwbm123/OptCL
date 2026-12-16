"""Paired endpoint and mechanism checks, all based on training partitions."""
import csv
import importlib.util
import json
import math
from pathlib import Path
from statistics import mean

here=Path(__file__).resolve().parent
out=here/"results"
study=here.parent/"matrix_retention_v171"
native=here.parent/"matrix_channels_v172"
spec=importlib.util.spec_from_file_location("diagnosis",study/"analyze.py")
diag=importlib.util.module_from_spec(spec)
spec.loader.exec_module(diag)
diag.out=out
read=diag.read
save=diag.save
fields=["ap","last","learn","af_old_endpoints","first","next","next_within","next_cross","next_current",*diag.measures]


def reference():
    rows=[]
    for location,targets in [(study,("reference","path")),(native,("empty",))]:
        with (location/"results"/"runs.csv").open() as f:
            for v in csv.DictReader(f):
                if v["rule"] in targets:
                    rows.append(dict(seed=int(v["seed"]),rule=v["rule"],**{k:float(v[k]) for k in fields}))
    assert len(rows)==6
    return rows


def analyze():
    plan=read(here/"plan.json")
    seeds=sorted({s for s,r in plan["jobs"]})
    assert len(seeds)==2 and len(plan["jobs"])==4 and plan["frozen"]
    assert set(map(tuple,plan["jobs"]))=={(s,r) for s in seeds for r in ["mean","mixed"]}
    baseline=read(native/"plan.json")
    ref={s:read(native/"results"/f"run-{i}.json") for i,(s,r) in enumerate(baseline["jobs"]) if r=="empty"}
    runs=[]
    changes=[]
    activity=[]
    cells=[]
    history=set()
    for idx,(s,r) in enumerate(plan["jobs"]):
        label=dict(seed=s,rule=r)
        a=read(out/f"run-{idx}.json")
        assert a["info"]==ref[s]["info"] and a["job"]==ref[s]["job"]
        assert a["gpu"]==5 and a["rule"]==r
        assert len(a["stages"])==5
        acc={}
        probes=[]
        for t,(x,y) in enumerate(zip(a["stages"],ref[s]["stages"],strict=True),1):
            assert x["stage"]==t and x["steps"]==x["selected_step"]==1420
            assert all(x[k]==y[k] for k in ("lr","replayed","stored_groups","epochs"))
            if t==1:
                assert x["grid"]==y["grid"],(s,r,"T1")
            z=x["checks"]
            history.add(x["history"])
            assert z["stored"]==22 and z["steps"]==1420
            assert z["samples"]==([9000] if t<5 else [])
            assert 0<=z["active"]<=22 and z["drift"]<1e-4
            assert z["peak"]["uphill"]==0 and z["peak"]["response"]<1e-4
            if t==1:
                assert z["peak"]["coverage"]==z["peak"]["response"]==0
            changes.append(dict(**label,stage=t,bytes=x["history"],active=z["active"],error=z["drift"],
                                **{u+"_"+k:v for u in ["early","mean","peak"] for k,v in z[u].items()}))
            assert len(x["grid"])==t
            for j,c in enumerate(x["grid"],1):
                assert c["task"]==j and c["lost_to"][t-1]==c["current"]
                score=acc[t,j]=diag.scores(c)
                assert abs(score["full"]-x["all"][j-1]*100)<1e-5
                cells.append(dict(**label,stage=t,task=j,**score))
            assert [v["step"]-1 for v in x["observations"]]==(plan["probes"] if t>1 else [])
            assert [v["old_samples"] for v in x["observations"]]==[v["old_samples"] for v in y["observations"]]
            probes.extend(x["observations"])
        for scope in ("all","matrices"):
            cols=[dict(step=v["step"],old_samples=v["old_samples"],**v[scope]) for v in probes]
            for name,items in [("all",cols),("first_32",[q for q in cols if q["step"]<=32]),
                               ("later",[q for q in cols if q["step"]>32])]:
                activity.append(dict(**label,scope=scope,window=name,**diag.work(items)))
        final=diag.mean_of([acc[5,j] for j in range(1,5)],diag.measures)
        later=diag.mean_of([acc[j+1,j] for j in range(1,5)],diag.measures)
        ap=mean(acc[5,j]["full"] for j in range(1,6))
        assert abs(ap-100*a["metrics"]["cl/avg_acc"])<1e-5
        af=mean(max(acc[k,j]["full"] for k in range(j,6))-acc[5,j]["full"] for j in range(1,5))
        runs.append(dict(**label,ap=ap,last=acc[5,5]["full"],learn=mean(acc[j,j]["full"] for j in range(1,6)),
                         af_old_endpoints=af,first=mean(acc[j,j]["full"] for j in range(1,5)),
                         next=later["full"],next_within=later["within"],next_cross=later["cross"],
                         next_current=later["current"],**final))
    assert len(history)==1 and len(cells)==60
    assert all(math.isfinite(x) for row in changes+runs+activity for x in row.values() if isinstance(x,float))
    all_runs=reference()+runs
    contrasts=[]
    for seed in seeds:
        group={v["rule"]:v for v in all_runs if v["seed"]==seed}
        for other in ("empty","mixed","path","reference"):
            diff={k:group["mean"][k]-group[other][k] for k in fields}
            assert abs(diff["full"]-diff["within"]+diff["cross"])<1e-5
            contrasts.append(dict(seed=seed,method="mean",other=other,**diff))
    summary=[dict(rule=r,**diag.mean_of([v for v in all_runs if v["rule"]==r],fields))
             for r in ["reference","path","empty","mixed","mean"]]
    for f,data in [("runs",runs),("tasks",cells),("summary",summary),("contrasts",contrasts),
                   ("response",changes),("activity",activity)]:
        save(f,data)
    avg=lambda r,k:mean(v[k] for v in contrasts if v["other"]==r)
    tests=dict(both=all(v["ap"]>0 and v["full"]>0 for v in contrasts if v["other"]=="empty"),
               ap=avg("empty","ap")>=1-1e-8,old=avg("empty","full")>=2-1e-8,
               direction=avg("mixed","full")>=1-1e-8,learn=avg("empty","learn")>=-1-1e-8,
               last=avg("empty","last")>=-1-1e-8)
    decision=dict(tests=tests,passed=all(tests.values()),bytes=next(iter(history)),steps=4*7100)
    (out/"decision.json").write_text(json.dumps(decision,indent=2,allow_nan=False)+"\n")
    print(decision)
    for v in summary:
        print(v["rule"],*(f"{k}={v[k]:.3f}" for k in ["ap","full","within","cross","current","learn","last"]))


if __name__=="__main__":
    analyze()
