"""Inputs, archived controls and repeated-measurement checks for the retained 224px stream."""
from pathlib import Path
from statistics import mean
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from matrix_independent_v380 import check as office
from matrix_alignment_v379 import check as pacs
from matrix_independent_v380.check import load, validate_readout, archive, hits

here=Path(__file__).resolve().parent
out=here/"results"
parents={"PACS":pacs,"Office-Home":office}
sizes={"PACS":(7,7993,1998,3780,11180103),"Office-Home":(65,12465,3123,5865,11209857)}
roles=("response","continuous","fogo")


def validate():
    p=load(here/"plan.json")
    assert __debug__ and p["version"]==382 and p["frozen"]
    assert p["seeds"]==[0,1] and p["datasets"]==["PACS"] and p["original_rows"]==[1,2,4,7,9,10]
    assert p["jobs"]==[[d,o,s,"online"] for o in range(3) for s in (0,1)
                       for d in (p["datasets"] if (s+o)%2==0 else p["datasets"][::-1])]
    assert p["max_seconds"]==21600 and p["cap_bytes"]==2_000_000_000
    assert p["profile"]=="upstream_initial" and p["memory_fraction"]==.1 and p["device"]==4
    for d in p["datasets"]:
        ref=parents[d]
        prev=ref.validate()
        assert p["orders"][d]==prev["orders"]
        for k in ("source","lr","model","epochs","batch_size","resolution","gain"):
            assert p[k]==prev[k]
    return p


def archived(d,o,s,a):
    ref=parents[d]
    plan=ref.validate()
    assert a in roles
    if d=="PACS" and a=="fogo":
        result=pacs.baseline(plan,o,s)
        row=plan["base_rows"][2*o+s]
        version=170
    else:
        row=plan["jobs"].index([o,s,a])
        result=ref.verify(row,ref.out/f"run-{row}.json",plan)
        version=result["version"]
    return result,ref.cells(result,plan,o,s,a),version,row


def prerequisite():
    for d,o,s,a in validate()["jobs"]:
        cases=[archived(d,o,s,x)[0] for x in roles]
        assert all(t["info"]==cases[0]["info"] for t in cases)
    return {"seeds":[0,1]}


def cells(r,d,o,s,a):
    width,training,test,total,params=sizes[d]
    base=archived(d,o,s,"response")[0]
    assert r["info"]==base["info"] and r["dataset"]==d and r["rule"]==a
    assert r["job"]==[0,0,o,s,1] and r["gpu"]==4
    assert r["elapsed"]>0 and math.isfinite(r["elapsed"])
    info=r["info"]
    assert sum(info["train"])==training and sum(info["tests"])==test
    assert len(r["stages"])==4
    grid={}
    step=0
    for i,t in enumerate(r["stages"]):
        assert t["stage"]==i+1 and t["epochs"]==15 and t["steps"]==15*((info["train"][i]+31)//32)
        assert t["start_step"]==step
        step+=t["steps"]
        assert t["end_step"]==step and t["history"]>0 and t["peak"]>0 and t["secs"]>0
        assert t["params"]==params and t["objects"]==62 and t["updated"]==width
        assert 0<t["first_norm"]<=1.001 and 0<t["head_norm"]<=1.001
        assert len(t["all"])==i+1
        for j,x in enumerate(t["all"]):
            n=info["tests"][j]
            h=round(x*n)
            assert 0<=h<=n and abs(h/n-x)<1.e-7
            grid[i,j]=h,n
    assert step==total
    m=r["metrics"]
    end=[grid[3,j][0]/grid[3,j][1] for j in range(4)]
    assert abs(mean(end)-m["cl/avg_acc"])<1.e-7 and abs(r["stages"][-1]["ap"]-mean(end))<1.e-7
    af=[]
    for j in range(3):
        best=m[f"final/best_ever_t{j}"]
        assert max(grid[i,j][0]/grid[i,j][1] for i in range(j,4))<=best+1.e-7 and best<=1
        af.append(best-end[j])
        assert abs(af[-1]-m[f"final/forgetting_t{j}"])<1.e-7
    assert abs(mean(af)-m["cl/forgetting"])<1.e-7 and abs(mean(af)-r["stages"][-1]["af"])<1.e-7
    validate_readout(r)
    return grid


def verify(i,path,p=None):
    p=p or validate()
    d,o,s,a=p["jobs"][i]
    r=load(path)
    assert r["row"]==i and r["version"]==382
    g=cells(r,d,o,s,a)
    assert r["profile"]==("sketch_first" if d=="PACS" and o==2 else "default")
    for t in r["stages"]:
        assert t["rates"]==[.00005,.00005,.000005] and t["head_group"]==1
        assert t["frozen"]==0 and t["snapshot"]==0 and t["active"]>0
        assert t["clocks"]==[t["end_step"]]*3 and t["task_ids"]==[0,0]
    first=archived(d,o,s,"fogo")[1][0,0]
    assert g[0,0]==first,("first domain control differs",g[0,0],first)
    return r
