"""Check the full grid, replay matching, work conservation and prespecified gates."""
import csv
import importlib.util
import math
from pathlib import Path
from statistics import mean

here=Path(__file__).resolve().parent
out=here/"results"
prior=here.parent/"matrix_retention_v171"
spec=importlib.util.spec_from_file_location("diagnosis",prior/"analyze.py")
diag=importlib.util.module_from_spec(spec)
spec.loader.exec_module(diag)
read=diag.read
diag.out=out
save=diag.save
scores=diag.scores
rules=("empty","mixed","unsigned","signed")
fields=["ap","last","learn","af_old_endpoints","first","next","next_within","next_cross","next_current",*diag.measures]


def counts(s):
    return s["replayed"],s["stored_groups"],[z["old_samples"] for z in s["observations"]]


def analyze():
    import json
    plan=read(here/"plan.json")
    seeds=sorted(set(s for s,r in plan["jobs"]))
    assert len(seeds)==2 and plan["frozen"] and len(plan["jobs"])==8
    assert set(map(tuple,plan["jobs"]))=={(s,r) for s in seeds for r in rules}
    old=read(prior/"plan.json")
    path={s:read(prior/"results"/f"run-{i}.json") for i,(s,r) in enumerate(old["jobs"]) if r=="path"}
    with (prior/"results"/"runs.csv").open() as f:
        controls=[dict(seed=int(row["seed"]),rule=row["rule"],**{k:float(row[k]) for k in fields})
                  for row in csv.DictReader(f) if row["rule"] in {"reference","path"}]
    assert len(controls)==4
    runs=[]
    tasks=[]
    activity=[]
    channels=[]
    budgets=set()
    first={}
    for i,(s,r) in enumerate(plan["jobs"]):
        record=read(out/f"run-{i}.json")
        label=dict(seed=s,rule=r)
        assert record["job"]==[1,3,0,s,1] and record["gpu"]==5 and record["rule"]==r
        assert record["info"]==path[s]["info"]
        acc={}
        probes=[]
        for t,(x,y) in enumerate(zip(record["stages"],path[s]["stages"],strict=True),1):
            assert (x["epochs"],x["steps"],x["stage"],x["lr"])==(20,1420,t,y["lr"])
            assert x["lr"]==[[0,.5*plan["rate"]],[71,plan["rate"]]]
            assert counts(x)==counts(y) and x["selected_step"]==1420
            assert len(x["grid"])==len(x["all"])==t
            if t==1:
                assert first.setdefault(s,x["grid"])==x["grid"]
            for j,q in enumerate(x["grid"],1):
                assert q["task"]==j and q["lost_to"][t-1]==q["current"] and sum(q["lost_to"][:t-1])==q["old"]
                v=acc[t,j]=scores(q)
                assert abs(v["full"]-100*x["all"][j-1])<1e-5
                tasks.append(dict(**label,stage=t,task=j,**v))
            z=x["checks"]
            assert z["stored"]==22 and z["steps"]==1420 and z["merge_error"]<1e-7
            expected=t>1 and r!="empty"
            assert z["history_used"]==expected and x["history"]>0
            assert x["active_bytes"]==(0 if r=="empty" else x["history"])
            budgets.add(x["history"])
            if not expected:
                assert z["peak"]["coverage"]==0. and z["mean"]["multiplier"]==1.
            if r in ("empty","unsigned"):
                assert z["peak"]["return_fraction"]==0.
            if t==2 and expected:
                f=z["first"]["coverage"]
                assert abs(z["first"]["multiplier"]-1/(1-plan["penalty"]/(1+plan["penalty"])*f))<1e-4
            assert z["peak"]["proposal_error"]<1e-4 and z["peak"]["root_error"]<1e-5
            channels.append(dict(**label,stage=t,bytes=x["history"],active_bytes=x["active_bytes"],
                                 **{a+"_"+k:q for a in ["first","mean","peak"] for k,q in z[a].items()}))
            assert [v["step"]-1 for v in x["observations"]]==(plan["probes"] if t>1 else [])
            probes.extend(x["observations"])
        for scope in ["all","matrices"]:
            cols=[dict(step=v["step"],old_samples=v["old_samples"],**v[scope]) for v in probes]
            for name,subset in [("all",cols),("first_32",[a for a in cols if a["step"]<=32]),
                                ("later",[a for a in cols if a["step"]>32])]:
                activity.append(dict(**label,scope=scope,window=name,**diag.work(subset)))
        final=diag.mean_of([acc[5,k] for k in range(1,5)],diag.measures)
        after=diag.mean_of([acc[k+1,k] for k in range(1,5)],diag.measures)
        learn=mean(acc[k,k]["full"] for k in range(1,6))
        ap=mean(acc[5,k]["full"] for k in range(1,6))
        assert abs(ap-100*record["metrics"]["cl/avg_acc"])<1e-5
        af=mean(max(acc[t,k]["full"] for t in range(k,6))-acc[5,k]["full"] for k in range(1,5))
        runs.append(dict(**label,ap=ap,last=acc[5,5]["full"],learn=learn,af_old_endpoints=af,
                         first=mean(acc[k,k]["full"] for k in range(1,5)),next=after["full"],
                         next_within=after["within"],next_cross=after["cross"],next_current=after["current"],**final))
    assert len(budgets)==1 and len(tasks)==120
    assert all(math.isfinite(z) for row in runs+channels+activity for z in row.values() if isinstance(z,float))
    all_runs=runs+controls
    contrasts=[]
    for s in seeds:
        group={z["rule"]:z for z in all_runs if z["seed"]==s}
        for r in ["empty","mixed","unsigned","path","reference"]:
            diff={k:group["signed"][k]-group[r][k] for k in fields}
            assert abs(diff["full"]-diff["within"]+diff["cross"])<1e-5
            contrasts.append(dict(seed=s,method="signed",other=r,**diff))
    summary=[dict(rule=r,**diag.mean_of([q for q in all_runs if q["rule"]==r],fields))
             for r in ["reference","path",*rules]]
    for f,table in [("runs",runs),("tasks",tasks),("summary",summary),("contrasts",contrasts),
                    ("channels",channels),("activity",activity)]:
        save(f,table)
    diff=lambda r,k:mean(z[k] for z in contrasts if z["other"]==r)
    tests=dict(both=all(z["ap"]>0 and z["full"]>0 for z in contrasts if z["other"]=="empty"),
               ap=diff("empty","ap")>=1-1e-8,old=diff("empty","full")>=2-1e-8,
               direction=diff("mixed","full")>=1-1e-8,
               learn=diff("empty","learn")>=-1-1e-8,last=diff("empty","last")>=-1-1e-8)
    signed=diff("unsigned","ap")>=-1e-8 and diff("unsigned","full")>=1-1e-8
    result=dict(tests=tests,direction_pass=all(tests.values()),extra_return_support=signed,
                bytes=next(iter(budgets)),n=len(runs),probes=len(runs)*4*23)
    (out/"decision.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result)
    for r in summary:
        print(r["rule"],*(f"{k}={r[k]:.3f}" for k in ["ap","full","within","cross","current","last","learn"]))


if __name__=="__main__":
    analyze()
