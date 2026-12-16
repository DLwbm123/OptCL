"""Same split, full ten-way accuracy, audited draws and old-group error attribution."""
import json
import sys
from pathlib import Path
from statistics import mean,stdev
import importlib.util

here=Path(__file__).resolve().parent
out=here/"results"
previous=here.parent/"matrix_scale_v176"
sys.path.insert(0,str(here.parent/"cifar_transfer_v180"))
from metrics import save,read
spec=importlib.util.spec_from_file_location("prior",previous/"analyze.py")
prior=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
schema=read(here.parent/"matrix_channel_path_v186"/"checks.json")
dims=schema["dimensions"]
counts=schema["elements"][:-1]+[512*10]


def check_history(s):
    j=s["stage"]
    assert s["history"]==88 and s["continuity_only"] and s["selected_step"]==1420
    assert s["lr"]==[[0,.05],[71,.1]]
    assert s["checks"]["mean"]["uphill"]==0 and s["checks"]["blocks"]==22
    if j<5:
        assert s["optimizer_history"]==4*sum(d*d for d in dims)
        assert [z["d"] for z in s["exposure"]]==dims
        assert all(abs(z["mass"]-j)<1.e-4 for z in s["exposure"])
    else:
        assert not s["optimizer_history"] and not s["exposure"]
    if j==1:
        assert not s["constraints"]
        return
    assert s["checks"]["violation"]>=-1e-4
    for z,n,d in zip(s["constraints"],counts,dims,strict=True):
        assert n==z["element_count"] and d==z["d"]
        assert abs(z["total_response"]-.03)<3.e-6 and abs(z["energy"]-(j-1))<1.e-4
        e=71*.0001**2+(1420-71)*.0002**2
        assert abs(z["bound"]-e*n*z["energy"]/z["price"])<z["bound"]*1.e-5+1.e-10
        assert -1.e-7<=z["local"]<=z["bound"]*1.001+1.e-7


def score(record,role,seed,plan,cells):
    assert record["gpu"]==(4 if role=="reset" else 6)
    assert record["rule"]==role and record["job"]==[1,3,0,seed,int(role!="reference")]
    assert record["info"]==dict(train=[9000]*5,tests=[1000]*5,sequence=[[2*i,2*i+1] for i in range(5)])
    assert len(record["stages"])==5
    samples,grid=[],{}
    for t,s in enumerate(record["stages"],1):
        assert t==s["stage"] and s["epochs"]==20 and s["steps"]==1420
        assert len(s["grid"])==len(s["all"])==t
        assert sum(s["replayed"])==(1420*16 if t>1 else 0) and sum(s["stored_groups"])==200
        assert [z["step"]-1 for z in s["observations"]]==(plan["probes"] if t>1 else [])
        samples.append([s["replayed"],s["stored_groups"],[q["old_samples"] for q in s["observations"]]])
        if role=="reset":
            check_history(s)
        for j,z in enumerate(s["grid"],1):
            row=prior.scores(z)
            assert z["task"]==j and abs(row["full"]-100*s["all"][j-1])<1.e-5
            grid[t,j]=row
            cells.append(dict(role=role,seed=seed,stage=t,task=j,**row))
    ap=mean(grid[5,i]["full"] for i in range(1,6))
    af=mean(max(grid[t,i]["full"] for t in range(i,6))-grid[5,i]["full"] for i in range(1,5))
    assert abs(ap-100*record["metrics"]["cl/avg_acc"])<1.e-6
    assert abs(record["metrics"]["cl/forgetting"]-s["af"])<1.e-6
    row=dict(role=role,seed=seed,ap=ap,af=af,old=mean(grid[5,i]["full"] for i in range(1,5)),
             learn=mean(grid[i,i]["full"] for i in range(1,6)),last=grid[5,5]["full"],
             first=grid[5,1]["full"],old_within=mean(grid[5,i]["within"] for i in range(1,5)),
             to_last=mean(grid[5,i]["current"] for i in range(1,5)),
             after_one=mean(grid[i+1,i]["full"] for i in range(1,5)),
             upstream_af=100*s["af"],steps=7100)
    return row,samples


def analyze():
    plan=read(here/"plan.json")
    assert plan["rules"]==["reset"]*2 and plan["baseline"]==[0,3] and plan["uniform"]==[1,4]
    new=[read(out/f"run-{i}.json") for i in range(2)]
    roles=["reference","rms","reset"]
    cells,rows,paired,summaries=[],[],[],[]
    for i,record in enumerate(new):
        seed=plan["jobs"][i][3]
        assert seed==73621+i
        old=[read(previous/"results"/f"run-{k}.json") for k in [3*i,3*i+1]]
        assert old[1]["stages"][0]["all"]==record["stages"][0]["all"]
        r,t=zip(*(score(v,k,seed,plan,cells) for k,v in zip(roles,old+[record],strict=True)))
        assert t[0]==t[1]==t[2]
        rows.extend(r)
        fields=list(r[-1])[2:]
        for row in r[:-1]:
            paired.append(dict(seed=seed,subtract=row["role"],**{f:r[-1][f]-row[f] for f in fields}))
    for name in roles:
        selected=[r for r in rows if r["role"]==name]
        summaries.append(dict(role=name,n=2,**{f:mean(r[f] for r in selected) for f in fields},
                              ap_sd=stdev(r["ap"] for r in selected)))
    assert abs(summaries[1]["ap"]-plan["prior_mean"])<1e-6
    ref=[r for r in paired if r["subtract"]=="reference"]
    avg=lambda f:mean(r[f] for r in ref)
    tests=dict(ap=avg("ap")>=plan["ap_gain"]-1e-8,wins=all(r["ap"]>1e-8 for r in ref),
               old=avg("old")>1e-8,af=avg("af")<-1e-8,learn=avg("learn")>=-plan["tolerance"]-1e-8,
               last=avg("last")>=-plan["tolerance"]-1e-8)
    extra=all(r["ap"]>1e-8 for r in paired if r["subtract"]=="rms")
    decision=dict(reference=tests,beats_uniform_both=extra,
                  selection="reset" if all(tests.values()) and extra else None)
    for name,block in [("cells",cells),("runs",rows),("paired",paired),("summary",summaries)]:
        save(out,name,block)
    (out/"decision.json").write_text(json.dumps(decision,indent=2)+"\n")
    print((out/"summary.csv").read_text(),decision)


if __name__=="__main__":
    analyze()
