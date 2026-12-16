"""A common paired test and two explicit, noninterchangeable AF conventions."""
from pathlib import Path
from statistics import mean,stdev
import json
import sys

here=Path(__file__).resolve().parent
out=here/"results"
sys.path.insert(0,str(here.parent/"matrix_channel_response_v184"))
from switch import phases
from metrics import save,read


def verify(s,n):
    stage=s["stage"]
    train=n in (5,10)
    assert train and s["history"]==88 and s["continuity_only"]
    assert s["checks"]["blocks"]==22 and s["steps"]==s["selected_step"]
    assert s["checks"]["mean"]["uphill"]==0 and s["checks"]["mean"]["gradient_work"]>0
    assert s["optimizer_history"]==(6979620 if stage<n else 0)
    assert len(s["exposure"])==(22 if stage<n else 0)
    assert all(abs(q["mass"]-stage)<1.e-4 for q in s["exposure"])
    if stage==1:
        assert not s["relative"]
        return
    assert len(s["relative"])==22 and s["checks"]["min_normal"]>=-1.e-4
    assert s["checks"]["min_work"]>=-1.e-4
    for r in s["relative"]:
        assert 0<=r["active"]<=1 and 0<=r["zero"]<=1 and r["gain"]>0
        assert 0<=r["distance"]<=r["quadratic"]*1.001+r["roundoff"]+1.e-7
        assert r["cross"]<=r["roundoff"]+1.e-7


def replay(s):
    return (s["replayed"],s["stored_groups"],[(v["step"],v["old_samples"]) for v in s["observations"]])


def evaluate(x,b,role,seed,cells,geometry,mechanism="relative"):
    n=5 if b==1 else 10
    count=1000 if b==1 else 500
    steps=1420 if b==1 else 1800
    assert x["job"]==[b,3,0,seed,int(role!="reference")] and x["rule"]==role
    assert x["gpu"]==(4 if b==3 or role==mechanism else 6)
    assert len(x["stages"])==n and x["info"]["train"]==[4500*10//n]*n
    assert x["info"]["tests"]==[count]*n
    assert sorted(sum(x["info"]["sequence"],[]))==list(range(10 if b==1 else 100))
    tag=dict(classes=10 if b==1 else 100,seed=seed,role=role)
    grid,local={},{}
    for t,s in enumerate(x["stages"],1):
        assert t==s["stage"] and steps==s["steps"] and len(s["all"])==t
        if role==mechanism:
            verify(s,n)
            for i,r in enumerate(s["relative"]):
                geometry.append(dict(**tag,stage=t,matrix=i,**r))
        if b==1:
            assert sum(s["stored_groups"])==200 and sum(s["replayed"])==(0 if t==1 else 16*steps)
        for j,value in enumerate(s["all"],1):
            assert 0<=value<=1 and abs(value*count-round(value*count))<1.e-4
            acc=grid[t,j]=100*value
            within=to_latest=""
            if b==1:
                part=s["grid"][j-1]
                assert part["n"]==count and abs(part["hits"]*100/count-acc)<1.e-6
                assert part["within"]-part["hits"]==sum(part["lost_to"])
                within=100*part["within"]/count
                to_latest=100*part["current"]/count
            elif "within" in s:
                within=100*s["within"][j-1]
            if within!="":
                assert 0<=acc<=within+1.e-6<=100.00001
                local[t,j]=within
            cells.append(dict(**tag,stage=t,task=j,accuracy=acc,within=within,lost_to_last=to_latest))
    z=phases(grid)
    end=mean(max(grid[t,j] for t in range(j,n+1))-grid[n,j] for j in range(1,n))
    upstream=100*x["metrics"]["cl/forgetting"]
    assert abs(z["ap"]-100*x["metrics"]["cl/avg_acc"])<1e-6 and abs(upstream-100*s["af"])<1.e-6
    return dict(**tag,ap=z["ap"],af=end if b==1 else upstream,old=mean(grid[n,j] for j in range(1,n)),
                learn=z["learn"],last=grid[n,n],first=grid[n,1],after_one=z["old_after_one"],
                first_switch=z["first_switch"],later=z["later"],end_af=end,upstream_af=upstream,
                steps=n*steps,old_within=mean(local[n,j] for j in range(1,n)) if local else "")


def decide(pairs,first,second,plan,candidate):
    ref=[r for r in pairs if r["subtract"]==first]
    other=[r for r in pairs if r["subtract"]==second]
    assert len(ref)==len(other)==len(candidate)==2
    avg=lambda k:mean(r[k] for r in ref)
    checks=dict(wins=all(r["ap"]>1.e-8 for r in ref),mean_ap=avg("ap")>=plan["ap_gain"]-1.e-8,
                old=avg("old")>1.e-8,af=avg("af")<-1.e-8,learn=avg("learn")>=-plan["tolerance"]-1.e-8,
                last=avg("last")>=-plan["tolerance"]-1.e-8)
    checks.update(vs_uniform=all(r["ap"]>1.e-8 for r in other),
                  best=mean(r["ap"] for r in candidate)>plan["previous_best"][int(candidate[0]["classes"]==100)]+1.e-8)
    return dict(passed=all(checks.values()),checks=checks)


def analyze():
    plan=read(here/"plan.json")
    current=[read(out/f"run-{i}.json") for i in range(4)]
    assert plan["rules"]==["relative"]*4 and plan["frozen"]
    runs,paired,summary,cells,geometry=[],[],[],[],[]
    tests={}
    for b,folder,offset,classes in [(1,"matrix_scale_v176",0,10),(3,"hundred_development_v181",2,100)]:
        for i in range(offset,offset+2):
            a,y=[read(here.parent/folder/"results"/f"run-{plan[k][i]}.json") for k in ["reference","uniform"]]
            x=current[i]
            seed=plan["jobs"][i][3]
            assert x["info"]==y["info"]==a["info"] and x["job"]==plan["jobs"][i]
            assert y["stages"][0]["all"]==x["stages"][0]["all"]
            if b==1:
                assert all(replay(z)==replay(v)==replay(w) for z,v,w in
                           zip(a["stages"],y["stages"],x["stages"],strict=True))
            z=[evaluate(raw,b,role,seed,cells,geometry) for raw,role in
               zip((a,y,x),("reference","rms","relative"),strict=True)]
            runs.extend(z)
            fields=list(z[-1])[3:-1]
            for row in z[:2]:
                paired.append(dict(classes=classes,seed=seed,subtract=row["role"],
                                   **{k:z[-1][k]-row[k] for k in fields}))
        for role in ("reference","rms","relative"):
            selected=[r for r in runs if r["classes"]==classes and r["role"]==role]
            summary.append(dict(classes=classes,role=role,n=len(selected),
                     **{k:mean(u[k] for u in selected) for k in fields},
                     ap_sd=stdev(u["ap"] for u in selected),
                     old_within=mean(r["old_within"] for r in selected) if selected[0]["old_within"]!="" else ""))
        tests[str(classes)]=decide([r for r in paired if r["classes"]==classes],"reference","rms",plan,selected)
    assert len(geometry)==22*(4+9)*2 and len(paired)==8 and len(runs)==12
    for title,values in [("runs",runs),("paired",paired),("summary",summary),("cells",cells),("geometry",geometry)]:
        save(out,title,values)
    result=dict(tests=tests,shared=all(d["passed"] for d in tests.values()),
                ablation=[int(k) for k,d in tests.items() if d["passed"]],selection=None)
    (out/"decision.json").write_text(json.dumps(result,indent=2)+"\n")
    print((out/"summary.csv").read_text(),result)


if __name__=="__main__":
    analyze()
