"""Evaluate the weighted-fit intervention only after all its paired controls are complete."""
from pathlib import Path
from statistics import mean,stdev
import json
import sys

here=Path(__file__).resolve().parent
out=here/"results"
prior=here.parent/"matrix_direction_attribution_v217"
sys.path.insert(0,str(here.parent/"cifar_transfer_v180"))
from metrics import read,save

fields=("ap","af","old","learn","last","early","first","within_old","gap_old","within_early",
        "gap_early","within_last","gap_last","switch","later","minutes","history_bytes")
roles=("fit","age_fit","restore","age","reference")
effects={
    "fit_minus_restore":(1,0,-1,0,0),
    "age_fit_minus_age":(0,1,0,-1,0),
    "fit_minus_age_fit":(1,-1,0,0,0),
    "restore_minus_age":(0,0,1,-1,0),
    "interaction":(1,-1,-1,1,0),
    "fit_minus_reference":(1,0,0,0,-1),
}


def measure(r,new,checks,cells):
    tag=dict(model=r["model"],order=r["order"],seed=r["seed"],role=r["rule"])
    assert r["phase"]==(218 if new else 217) and r["device"]==4 and r["split"]=="development"
    assert len(r["stages"])==10 and r["job"][3:]==[r["order"],r["seed"]]
    a={}
    for t,s in enumerate(r["stages"],1):
        assert s["steps"]==540 and s["stage"]==t and s["frozen"]==10*(t-1)
        assert len(s["hits"])==len(s["total"])==len(s["groups"])==len(s["within"])==t
        assert s["peak"]>0 and s["loop"]>0
        if new:
            assert s["matrices"]==(21 if r["model"]=="cnn" else 52)
            assert s["carried"]==(s["matrices"]-1 if t>1 else 0)
            assert s["state"]==(4*s["matrices"] if r["rule"]=="age_fit" else
                                (291560 if r["model"]=="cnn" else 362592))
            assert s["uphill"]==0 and s["gradient_work"]>0
            assert max(s["proposal_uphill"],s["proposal_violation"],s["max_energy_excess"])<1.e-4
            lim,b=s["limits"],s["budget"]
            assert 0<lim["peak_gain"]<=50 and lim["fallback"]==0
            assert lim["rounding_error"]<1.e-3 and lim["uphill_fraction"]<1.e-5
            assert max(lim[k] for k in ("worse","excess","relative_error"))<1.e-9
            assert 0<b["gain"]<=b["conservation_gain"]+1.e-8
            assert abs(b["retained"]+b["fit_loss"]-1.)<1.e-8
            assert abs(b["retained"]-b["ratio"])<1.e-3 and b["fit_loss"]<=b["restore_loss"]+1.e-8
            assert abs(b["shared_actual"]+b["fresh_actual"]-s["gradient_work"])<1.e-6
            checks.append(dict(**tag,stage=t,**lim,**b))
        for j,(h,k,u,row) in enumerate(zip(s["hits"],s["total"],s["within"],s["groups"],strict=True),1):
            assert 0<=h<=u<=k==500==sum(row) and h<=row[j-1] and len(row)==t
            a[t,j]=h/5.
            cells.append(dict(**tag,stage=t,task=j,hits=h,total=k,within=u,
                              assigned_first=row[0],assigned_last=row[-1]))
    s=r["stages"][-1]
    old=mean(a[10,j] for j in range(1,10))
    early=mean(a[10,j] for j in range(1,6))
    within=mean(s["within"][:-1])/5.
    start=mean(s["within"][:5])/5.
    learn=mean(a[j,j] for j in range(1,11))
    switch=sum(a[j,j]-a[j+1,j] for j in range(1,10))/10.
    later=sum(a[j+1,j]-a[10,j] for j in range(1,10))/10.
    ap=mean(a[10,j] for j in range(1,11))
    assert abs(learn-switch-later-ap)<1.e-8
    return dict(**tag,ap=ap,old=old,af=mean(max(a[t,j] for t in range(j,11))-a[10,j] for j in range(1,10)),
                learn=learn,last=a[10,10],early=early,first=a[10,1],within_old=within,gap_old=within-old,
                within_early=start,gap_early=start-early,within_last=s["within"][-1]/5.,
                gap_last=s["within"][-1]/5.-a[10,10],switch=switch,later=later,
                minutes=sum(t["loop"] for t in r["stages"])/60.,
                history_bytes=max(t["state"] for t in r["stages"]))


def decide(summary,paired,plan,key):
    r=next(x for x in summary if x["role"]==key)
    tol=plan["tolerance"]
    tests=dict(old=r["old"]>0,learn=r["learn"]>=-tol,last=r["last"]>=-tol)
    if key=="fit_minus_restore":
        tests.update(early=r["early"]>0,af=r["af"]<0,ap=r["ap"]>=-tol)
    else:
        tests.update(ap=r["ap"]>=(plan["min_external"] if key=="fit_minus_reference" else plan["min_control"]),
                     wins=all(x["ap"]>0 for x in paired if x["role"]==key))
        if key=="fit_minus_reference":
            tests.update(af=r["af"]<0)
    return dict(checks=tests,passed=all(tests.values()))


def analyze():
    plan=read(here/"plan.json")
    previous=read(prior/"plan.json")
    assert plan["frozen"] and plan["replay_owner"] is None and plan["skip_formal"]
    assert all(plan[k]==previous[k] for k in ("source","pairs","rate","epochs","models","target","reference_rates"))
    assert set(read(prior/"results"/"decision.json"))==set(plan["models"])
    data=[read(out/f"run-{i}.json") for i in range(8)]
    assert all(r["job"]==plan["jobs"][i] and r["rule"]==plan["rules"][i] for i,r in enumerate(data))
    rows,paired,summary,checks,cells=[],[],[],[],[]
    decision={}
    for m,model in enumerate(plan["models"]):
        local=[]
        for j in range(2):
            k=2*j+m
            group=[data[k],data[4+k]]
            for name,idx in plan["comparators"].items():
                r=read(prior/"results"/f"run-{idx[k]}.json")
                assert r["rule"]==name and r["job"]==previous["jobs"][idx[k]]
                group.append(r)
            sample=[]
            for r,role in zip(group,roles,strict=True):
                assert r["model"]==model and r["rule"]==role and r["job"][1:]==data[k]["job"][1:]
                assert r["sequence"]==data[k]["sequence"] and r["job"][3:]==plan["pairs"][j]
                for a,b in zip(r["stages"],data[k]["stages"],strict=True):
                    assert all(a[q]==b[q] for q in ("total","steps","nparam","frozen"))
                if role!="reference":
                    assert all(r["stages"][0][q]==data[k]["stages"][0][q] for q in ("hits","within"))
                sample.append(measure(r,role in ("fit","age_fit"),checks,cells))
            rows.extend(sample)
            for name,sign in effects.items():
                diff={q:sum(s*r[q] for r,s in zip(sample,sign,strict=True)) for q in fields}
                assert abs(diff["ap"]-.9*diff["old"]-.1*diff["last"])<1.e-8
                paired.append(dict(model=model,order=data[k]["order"],seed=data[k]["seed"],role=name,**diff))
        for key in list(roles)+list(effects):
            part=[r for r in rows+paired if r["model"]==model and r["role"]==key]
            assert len(part)==2
            local.append(dict(model=model,role=key,n=2,**{q:mean(x[q] for x in part) for q in fields},
                              **{q+"_sd":stdev(x[q] for x in part) for q in fields}))
        summary.extend(local)
        decision[model]={key:decide(local,[x for x in paired if x["model"]==model],plan,key)
                         for key in ("fit_minus_restore","fit_minus_age_fit","fit_minus_reference")}
    decision["passed"]=all(row["passed"] for v in decision.values() for row in v.values())
    for name,table in (("runs",rows),("cells",cells),("checks",checks),("paired",paired),("summary",summary)):
        save(out,name,table)
    (out/"decision.json").write_text(json.dumps(decision,indent=2,allow_nan=False)+"\n")
    for r in summary:
        print(r["model"],r["role"],*[round(r[k],3) for k in fields[:6]])


if __name__=="__main__":
    analyze()
