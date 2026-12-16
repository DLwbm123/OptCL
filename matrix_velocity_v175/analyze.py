"""Compare the four cells of the prespecified velocity and step-size study."""
import csv
import importlib.util
import json
import math
from pathlib import Path
from statistics import mean

here=Path(__file__).resolve().parent
out=here/"results"
study=here.parent/"matrix_mean_v174"
spec=importlib.util.spec_from_file_location("records",study/"analyze.py")
ref=importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
diag=ref.diag
diag.out=out
read=diag.read
save=diag.save
fields=ref.fields
rules=("inertia","rms","both")


def scores(x,idx,seed,arm,original,cells,logs,activity):
    tag=dict(seed=seed,rule=arm)
    assert x["job"]==original["job"] and x["info"]==original["info"]
    assert x["rule"]==arm and x["gpu"]==5
    acc={}
    probes=[]
    for t,(s,r) in enumerate(zip(x["stages"],original["stages"],strict=True),1):
        assert t==s["stage"] and s["steps"]==s["selected_step"]==1420
        assert all(s[k]==r[k] for k in ("lr","replayed","stored_groups","epochs"))
        q=s["checks"]
        assert q["steps"]==1420 and q["stored"]==22 and s["history"]==22*4
        assert (q["momentum_bytes"]>0)==(arm!="rms")
        assert q["mean"]["driver_work"]>0
        if arm=="rms":
            assert abs(q["mean"]["alignment"]-1)<1e-6
        logs.append(dict(**tag,stage=t,bytes=q["momentum_bytes"],scale=q["parameter_norm_ratio"],
                         **{u+"_"+k:v for u in ("early","mean","peak") for k,v in q[u].items()}))
        assert len(s["grid"])==len(s["all"])==t
        for j,z in enumerate(s["grid"],1):
            assert z["task"]==j and z["lost_to"][t-1]==z["current"]
            a=acc[t,j]=diag.scores(z)
            assert abs(a["full"]-s["all"][j-1]*100)<1e-5
            cells.append(dict(**tag,stage=t,task=j,**a))
        assert [(z["step"],z["old_samples"]) for z in s["observations"]]==[
            (z["step"],z["old_samples"]) for z in r["observations"]]
        probes.extend(s["observations"])
    assert len(probes)==92
    for scope in ("all","matrices"):
        cols=[dict(step=v["step"],old_samples=v["old_samples"],**v[scope]) for v in probes]
        for name,items in [("all",cols),("first_32",[q for q in cols if q["step"]<=32]),
                           ("later",[q for q in cols if q["step"]>32])]:
            activity.append(dict(**tag,scope=scope,window=name,**diag.work(items)))
    final=diag.mean_of([acc[5,j] for j in range(1,5)],diag.measures)
    later=diag.mean_of([acc[j+1,j] for j in range(1,5)],diag.measures)
    ap=mean(acc[5,j]["full"] for j in range(1,6))
    assert abs(ap-100*x["metrics"]["cl/avg_acc"])<1e-5
    af=mean(max(acc[k,j]["full"] for k in range(j,6))-acc[5,j]["full"] for j in range(1,5))
    return dict(**tag,ap=ap,last=acc[5,5]["full"],learn=mean(acc[j,j]["full"] for j in range(1,6)),
                af_old_endpoints=af,first=mean(acc[j,j]["full"] for j in range(1,5)),
                next=later["full"],next_within=later["within"],next_cross=later["cross"],
                next_current=later["current"],**final)


def analyze():
    plan=read(here/"plan.json")
    seeds=sorted({s for s,r in plan["jobs"]})
    assert len(seeds)==2 and len(plan["jobs"])==6 and plan["frozen"]
    assert set(map(tuple,plan["jobs"]))=={(s,r) for s in seeds for r in rules}
    base=read(ref.native/"plan.json")
    refdata={s:read(ref.native/"results"/f"run-{i}.json") for i,(s,r) in enumerate(base["jobs"]) if r=="empty"}
    cells=[]
    logs=[]
    activity=[]
    runs=[scores(read(out/f"run-{i}.json"),i,s,r,refdata[s],cells,logs,activity)
          for i,(s,r) in enumerate(plan["jobs"])]
    assert len(cells)==90 and len(logs)==30
    assert all(math.isfinite(v) for a in runs+activity+logs for v in a.values() if isinstance(v,float))
    all_runs=ref.reference()+runs
    contrasts=[]
    for s in seeds:
        group={v["rule"]:v for v in all_runs if v["seed"]==s}
        for a,b in [("inertia","empty"),("both","rms"),("rms","empty"),("both","inertia"),
                    ("both","path"),("both","reference")]:
            d={k:group[a][k]-group[b][k] for k in fields}
            assert abs(d["full"]-d["within"]+d["cross"])<1e-5
            contrasts.append(dict(seed=s,method=a,other=b,**d))
        delta={k:group["both"][k]-group["rms"][k]-group["inertia"][k]+group["empty"][k] for k in fields}
        contrasts.append(dict(seed=s,method="interaction",other="factorial",**delta))
    summary=[dict(rule=r,**diag.mean_of([v for v in all_runs if v["rule"]==r],fields))
             for r in ["reference","path","empty",*rules]]
    for f,data in [("runs",runs),("tasks",cells),("summary",summary),("contrasts",contrasts),
                   ("velocity",logs),("activity",activity)]:
        save(f,data)
    target=[v for v in contrasts if v["method"]=="both" and v["other"]=="path"]
    assert len(target)==2
    tests=dict(both=all(v["ap"]>0 and v["full"]>0 for v in target),
               ap=mean(v["ap"] for v in target)>=2-1e-8,learn=mean(v["learn"] for v in target)>=-1-1e-8,
               last=mean(v["last"] for v in target)>=-1-1e-8)
    result=dict(tests=tests,passed=all(tests.values()),n=len(runs),updates=7100*len(runs))
    (out/"decision.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result)
    for v in summary:
        print(v["rule"],*(f"{k}={v[k]:.3f}" for k in ["ap","full","within","cross","current","learn","last"]))


if __name__=="__main__":
    analyze()
