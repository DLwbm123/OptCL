"""Check equal step budgets and compare the effect of real motion directions."""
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
rules=("uniform","scrambled","motion")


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
        assert q["steps"]==1420 and q["stored"]==22
        assert q["windows"]==45 and s["history"]>0
        assert q["peak"]["uphill"]==q["peak"]["negative"]==0
        assert 0<q["min_eigen"]<=1<=q["max_eigen"]<=2.00001
        if arm=="uniform" or t==1:
            assert q["min_eigen"]==q["max_eigen"]==1
            assert abs(q["mean"]["relative_energy"]-1)<1e-5
        assert abs(q["mean"]["norm"]-r["checks"]["mean"]["norm"])<1e-4
        logs.append(dict(**tag,stage=t,bytes=s["history"],minimum=q["min_eigen"],maximum=q["max_eigen"],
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
    assert plan["frozen"] and len(seeds)==2 and len(plan["jobs"])==6
    assert set(map(tuple,plan["jobs"]))=={(s,r) for s in seeds for r in rules}
    other=here.parent/"matrix_velocity_v175"
    orig=read(other/"plan.json")
    refdata={s:read(other/"results"/f"run-{i}.json") for i,(s,r) in enumerate(orig["jobs"]) if r=="rms"}
    cells=[]
    logs=[]
    activity=[]
    first={}
    runs=[]
    for i,(s,r) in enumerate(plan["jobs"]):
        x=read(out/f"run-{i}.json")
        assert first.setdefault(s,x["stages"][0]["grid"])==x["stages"][0]["grid"]
        assert x["gpu"]==plan["devices"][i]
        runs.append(scores(x,i,s,r,refdata[s],cells,logs,activity))
    assert len(cells)==90 and len(logs)==30 and len({v["bytes"] for v in logs})==1
    assert all(math.isfinite(v) for row in runs+activity+logs for v in row.values() if isinstance(v,float))
    all_runs=runs+[r for r in ref.reference() if r["rule"]=="reference"]
    with (other/"results"/"runs.csv").open() as f:
        for r in csv.DictReader(f):
            if r["rule"]=="rms":
                all_runs.append(dict(seed=int(r["seed"]),rule="rms",**{k:float(r[k]) for k in fields}))
    contrasts=[]
    for s in seeds:
        group={v["rule"]:v for v in all_runs if v["seed"]==s}
        for b in ("uniform","scrambled","reference","rms"):
            d={k:group["motion"][k]-group[b][k] for k in fields}
            assert abs(d["full"]-d["within"]+d["cross"])<1e-5
            contrasts.append(dict(seed=s,method="motion",other=b,**d))
    summary=[dict(rule=r,**diag.mean_of([v for v in all_runs if v["rule"]==r],fields))
             for r in ["reference","rms",*rules]]
    for f,data in [("runs",runs),("tasks",cells),("summary",summary),("contrasts",contrasts),
                   ("allocation",logs),("activity",activity)]:
        save(f,data)
    tests={}
    for other in ("reference","uniform","scrambled"):
        z=[v for v in contrasts if v["other"]==other]
        assert len(z)==2
        av=lambda k:mean(v[k] for v in z)
        official=other=="reference"
        tests[other]=dict(both_ap=all(v["ap"]>0 for v in z),mean_ap=av("ap")>=(2 if official else 1)-1e-8,
                          old=all(v["full"]>0 for v in z) if official else av("full")>=-1e-8,
                          learn=av("learn")>=-1-1e-8,last=av("last")>=-1-1e-8)
    result=dict(tests=tests,history=all(all(tests[k].values()) for k in ("uniform","scrambled")),
                reference=all(tests["reference"].values()),n=len(runs),updates=7100*len(runs),
                bytes=logs[0]["bytes"])
    result["passed"]=result["history"] and result["reference"]
    (out/"decision.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result)
    for v in summary:
        print(v["rule"],*(f"{k}={v[k]:.3f}" for k in ["ap","full","within","cross","current","learn","last"]))


if __name__=="__main__":
    analyze()
