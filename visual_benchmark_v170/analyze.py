"""Analyze only complete pairs. Never select a method using these numbers."""
from pathlib import Path
from statistics import mean,stdev
import json
import math
import csv

here=Path(__file__).resolve().parent
out=here/"results"
read=lambda p:json.loads(p.read_text())
plan=read(here/"plan.json")
extension=read(here/"supplement.json")
repair=read(here/"recovery.json")
task_repair=read(here/"task_recovery.json")
assert repair["limit"]==1e-4 and (repair["bench"],repair["optimizer"])==(3,1)
assert {z["seed"] for z in repair["failed_attempts"] if z["boundary_bits"]==64}==set(repair["accumulate64_seeds"])
assert task_repair["limit"]==1e-4 and (task_repair["bench"],task_repair["optimizer"])==(2,1)
assert {z["seed"] for z in task_repair["failed_attempts"]}==set(task_repair["audit_seeds"])
assert {z["seed"] for z in task_repair["failed_attempts"] if z["boundary_bits"]==64}==set(task_repair["accumulate64_seeds"])
assert extension["start_id"]==len(plan["jobs"]) and extension["frozen"]
for field in ("jobs","devices"):
    plan[field]=plan[field]+extension[field]
bench=["PACS","CIFAR-10","CIFAR-100 Task-IL","CIFAR-100 Class-IL"]
modes=["plain","ER","EWC","DER++"]
stats="ap af old last learn first end_af all_ap minutes state_mb peak_mib".split()
keys=[(0,r) for r in range(4)]+[(1,3),(2,0),(3,3)]


def save(name,rows):
    if not rows:
        return
    with (out/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        for z in rows:
            w.writerow({k:round(v,6) if isinstance(v,float) else v for k,v in z.items()})


def boundary(row,stage,checks):
    precision=checks.get("boundary_precision")
    signature=checks["signature"]
    bits=checks.get("accumulation_bits",32)
    extra=checks.get("temporary_bytes",0)
    b,_,_,seed,_=plan["jobs"][row]
    active=repair if b==3 else task_repair
    assert bits==(64 if seed in active["accumulate64_seeds"] else 32)
    watched=b==2 and seed in task_repair["audit_seeds"]
    assert (extra>0)==(bits==64 or watched)
    tag=dict(bench=bench[b],row=row,stage=stage,accumulation_bits=bits,temporary_bytes=extra,
             restored_step=checks.get("restored_step",""),parallel_sum_micro="")
    if precision is None:
        assert row==67 or (b==2 and not watched)
        return dict(**tag,fp32_micro=1e6*signature,fp64_micro="",peak_group="",coordinate="")
    items=precision["components"]
    groups=max(t[0] for t in items if t[1]!="fresh")+1
    labels=[(i,k) for i in range(groups) for k in ("history","right","left")]
    if b==2:
        assert watched and checks.get("observer_only",False)==(bits==32)
        assert math.isfinite(precision["independent_sum_error"])
        tag["parallel_sum_micro"]=1e6*precision["independent_sum_error"]
        labels.append((groups,"fresh"))
    assert [(z[0],z[1]) for z in items]==labels
    assert all(len(t)==6 and all(math.isfinite(x) and x>=0 for x in t[2:]) for t in items)
    assert all(abs(x-y)<=d+1e-12 for _,_,x,y,_,d in items)
    peak=max(items,key=lambda t:t[2])
    assert peak[2]==precision["raw"]
    assert max(z[3] for z in items)==precision["checked"]==signature<1e-4
    return dict(**tag,fp32_micro=1e6*peak[2],fp64_micro=1e6*signature,
                peak_group=peak[0],coordinate=peak[1])


def inspect(i,candidate,cells,precision):
    job=plan["jobs"][i]
    b,r,o,s,a=job
    record=read(out/f"run-{i}.json")
    assert record["job"]==job and record["gpu"]==plan["devices"][i] and record["rule"]==("reference" if not a else candidate)
    z=record["stages"]
    n=[4,5,10,10][b]
    assert len(z)==n
    tag=dict(bench=bench[b],method=modes[r],pair=i//2,order=o,seed=s)
    method="FOGO" if a==0 else "v169"
    run=dict(**tag,optimizer=method,row=i,device=plan["devices"][i])
    counts=record["info"]["tests"]
    acc=[]
    for j,v in enumerate(z):
        assert v["stage"]==j+1 and v["steps"]==math.ceil(record["info"]["train"][j]/[32,128,64,128][b])*v["epochs"]
        assert v["epochs"]==[15,20,200,50][b] if b!=2 else 1<=v["selected_epoch"]<=v["epochs"]<=200
        assert v["history"]>0 and v["secs"]>0 and v["exit_s"]>=0
        if a:
            c=v["checks"]
            assert c["steps"]==v["steps"] and max(c["errors"]+[c["signature"]])<1e-4
            assert c["added"]==int(b==2)
            if b>=2 and j:
                precision.append(boundary(i,j+1,c))
            if b==2:
                assert v["selected_step"]==v["selected_epoch"]*75
                if s in task_repair["audit_seeds"]:
                    assert c["restored_step"]==v["selected_step"]
        arr=v["masked"] if b==2 else v["all"]
        assert len(arr)==len(v["all"])==j+1
        assert all(0<=q<=1 for q in arr+v["all"])
        assert all(abs(x*count-round(x*count))<1e-3 for x,count in zip(arr,counts))
        acc.append([x*100 for x in arr])
        for k,q in enumerate(arr):
            cells.append(dict(**run,stage=j+1,task=k+1,acc=q*100,total=counts[k],hits=round(q*counts[k]),
                              all_classes=100*v["all"][k],epochs=v["epochs"],steps=v["steps"],
                              best_epoch=v.get("selected_epoch","")))
    diag=[h[-1] for h in acc]
    final=acc[-1]
    endpoint=mean(max(acc[j][i] for j in range(i,n))-final[i] for i in range(n-1))
    original=record["metrics"]
    assert abs(original["cl/avg_acc"]-mean(z[-1]["all"]))<1e-7
    assert abs(original["cl/forgetting"]-z[-1]["af"])<1e-7
    forget=endpoint if b==2 else 100*original["cl/forgetting"]
    values=dict(ap=mean(final),af=forget,old=mean(final[:-1]),last=final[-1],learn=mean(diag),
                first=final[0],end_af=endpoint,all_ap=mean(z[-1]["all"])*100,
                minutes=sum(v["secs"]+v["exit_s"] for v in z)/60,state_mb=max(v["history"] for v in z[:-1])/1e6,
                peak_mib=max(v["peak"] for v in z)/2**20)
    assert all(math.isfinite(x) for x in values.values())
    return dict(**run,**values,wall_minutes=record["elapsed"]/60,total_steps=sum(v["steps"] for v in z)),record["info"]


def analyze(complete=False):
    choice=read(here/"selection.json")
    assert choice["frozen"] and len(plan["jobs"])==len(set(map(tuple,plan["jobs"])))==76
    runs,cells,paired,table,delta=[],[],[],[],[]
    precision=[]
    for i in range(0,len(plan["jobs"]),2):
        assert plan["jobs"][i][:-1]==plan["jobs"][i+1][:-1] and [plan["jobs"][k][-1] for k in (i,i+1)]==[0,1]
        if not all((out/f"run-{k}.json").exists() for k in (i,i+1)):
            assert not complete,i
            continue
        first,u=inspect(i,choice["rule"],cells,precision)
        second,v=inspect(i+1,choice["rule"],cells,precision)
        assert u==v and first["device"]==second["device"]
        runs.extend([first,second])
        tag={k:first[k] for k in ("bench","method","pair","order","seed")}
        paired.append(dict(**tag,**{k:second[k]-first[k] for k in stats}))
    for b,r in keys:
        label=dict(bench=bench[b],method=modes[r])
        same=lambda v:all(v[k]==s for k,s in label.items())
        pairs=list(filter(same,paired))
        if not pairs:
            continue
        n=len(pairs)
        if complete:
            assert n==[6,5,4,5][b]
            expected=({(o,s) for o in range(3) for s in range(2)} if b==0 else
                      {(0,s) for s in (range(1,6) if b in (1,3) else range(4))})
            assert {(p["order"],p["seed"]) for p in pairs}==expected
        for method in ("FOGO","v169"):
            subset=[z for z in runs if same(z) and z["optimizer"]==method]
            assert len(subset)==n
            table.append(dict(**label,optimizer=method,n=n,
                              **{k:mean(v[k] for v in subset) for k in stats},
                              **{k+"_sd":stdev(v[k] for v in subset) if n>1 else "" for k in stats}))
        diff={k:mean(v[k] for v in pairs) for k in stats}
        delta.append(dict(**label,n=n,**diff,ap_wins=sum(v["ap"]>1e-9 for v in pairs),
                          af_wins=sum(v["af"]<-1e-9 for v in pairs),old_wins=sum(v["old"]>1e-9 for v in pairs)))
        print(bench[b],modes[r],n,"FOGO vs candidate AP AF",*(round(z[k],3) for z in table[-2:] for k in ["ap","af"]))
    if complete:
        assert len(runs)==76 and len(delta)==7
        assert len(cells)==48*10+10*15+18*55
        assert len(precision)==9*(5+4)
    save("boundary",precision)
    subsets=[]
    for policy in (task_repair,repair):
        name=bench[policy["bench"]]
        selected=[r for r in paired if r["bench"]==name]
        fixed=policy["accumulate64_seeds"]
        for tag,group in [("all",selected),
                          ("original_accumulation",[r for r in selected if r["seed"] not in fixed]),
                          ("repaired",[r for r in selected if r["seed"] in fixed])]:
            if group:
                subsets.append(dict(bench=name,subset=tag,n=len(group),seeds=" ".join(str(v["seed"]) for v in group),
                                    **{k:mean(v[k] for v in group) for k in ("ap","af","old","last","learn","end_af")}))
    save("numerical-subsets",subsets)
    for name,rows in [("streams",runs),("tasks",cells),("paired",paired),("summary",table),("contrasts",delta)]:
        save(name,rows)


if __name__=="__main__":
    import sys
    analyze(complete="--partial" not in sys.argv)
