"""Check split identity with Office-Home and validate the full transformer trajectories."""
import sys
from pathlib import Path
import math
from statistics import mean
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from matrix_stream_v382.records import archived, load, office, archive, hits, validate_readout

here=Path(__file__).resolve().parent
out=here/"results"
arms=("continuous","response")


def validate():
    p=load(here/"plan.json")
    q=office.validate()
    assert p["version"]==384 and p["model"]=="DeiT-Tiny"
    assert p["max_seconds"]==18000 and p["cap_bytes"]==2_000_000_000
    assert p["weights"]=="80e968688553f219e4a86f940ed945a23709c16f"
    for k in ("orders","domains","seeds","dataset","resolution","batch_size","epochs","precision",
              "frozen","gain","rule_revision","lr","labels","device","memory_fraction","source","clip"):
        assert p[k]==q[k]
    assert p["jobs"]==[[j//2,j%2,arms[(j+k)%2]] for j in range(6) for k in range(2)]
    return p


def prerequisite():
    plan=validate()
    for o,s,a in plan["jobs"]:
        archived("Office-Home",o,s,a)
    return {"seeds":plan["seeds"]}


def cells(r,o,s,a):
    ref=archived("Office-Home",o,s,a)[0]
    assert r["job"]==ref["job"] and r["rule"]==a and r["dataset"]=="Office-Home"
    assert r["info"]==ref["info"] and r["model"]=="DeiT-Tiny"
    assert r["gpu"]==4 and r["elapsed"]>0 and math.isfinite(r["elapsed"])
    assert len(r["stages"])==4
    grid={}
    step=0
    for i,t in enumerate(r["stages"]):
        assert t["stage"]==i+1 and t["steps"]==ref["stages"][i]["steps"] and t["epochs"]==15
        assert t["start_step"]==step and t["rates"]==[.00005]
        step+=t["steps"]
        assert t["end_step"]==step and t["tick"]==(step if a=="response" else None)
        assert t["history"]>0 and t["peak"]>0 and t["secs"]>0 and 0<=t["gram"]<.001
        assert t["objects"]==152 and t["params"]==5536961 and t["updated"]==65
        assert 0<t["first_norm"]<=1.001 and 0<t["head_norm"]<=1.001
        assert len(t["all"])==i+1
        for j,x in enumerate(t["all"]):
            n=r["info"]["tests"][j]
            h=round(x*n)
            assert 0<=h<=n and abs(h/n-x)<1.e-7
            grid[i,j]=h,n
    assert step==5865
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
    o,s,a=p["jobs"][i]
    r=load(path)
    assert r["version"]==384 and r["row"]==i
    cells(r,o,s,a)
    if i%2:
        u=load(out/f"run-{i-1}.json")
        assert r["info"]==u["info"]
        for k in ("first_norm","head_norm"):
            assert math.isclose(r["stages"][0][k],u["stages"][0][k],rel_tol=1.e-6,abs_tol=1.e-7)
    return r
