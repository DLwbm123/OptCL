"""Validate the reference, counts, update clocks and first-domain negative control."""
import json
import math
from pathlib import Path
from statistics import mean

here = Path(__file__).resolve().parent
out = here/"results"
archive = here.parent/"visual_benchmark_v170"
arms = ("continuous", "response", "restart")
source = "59a769f53c781c7ce5351551b1a4e948f6ca1619"


def load(path):
    return json.loads(path.read_text())


def validate():
    p=load(here/"plan.json")
    ref=load(archive/"plan.json")
    assert __debug__ and p["version"]==379 and p["frozen"] and ref["frozen"]
    assert p["source"]==ref["source"]==source
    assert p["orders"]==[["photo","art_painting","cartoon","sketch"],
                         ["art_painting","cartoon","sketch","photo"],
                         ["sketch","photo","cartoon","art_painting"]]
    assert p["seeds"]==[0,1] and p["base_rows"]==[0,6,8,10,12,14]
    assert p["lr"]==5e-5 and p["gain"]==.05395185521001596
    assert p["model"]=="ResNet-18" and p["rule"]=="ResponseAdam"
    assert p["device"]==4 and p["max_seconds"]==28800 and p["memory_fraction"]==.10
    assert [p["epochs"],p["resolution"],p["batch_size"]]==[15,224,32]
    assert len(p["jobs"])==18
    for j,i in enumerate(p["base_rows"]):
        o,s=divmod(j,2)
        assert ref["jobs"][i]==[0,0,o,s,0]
        assert p["jobs"][3*j:3*j+3]==[[o,s,arms[(j+d)%3]]for d in range(3)]
    return p


def cells(r,p,order,seed,arm):
    """All stored accuracies must have unique integer numerators."""
    base=arm=="fogo"
    assert r["job"]==[0,0,order,seed,int(not base)]
    assert r["rule"]==("reference" if base else arm)
    z=r["info"]
    assert len(z["sequence"])==len(z["tests"])==len(z["train"])==len(r["stages"])==4
    assert sum(z["tests"])==1998 and sum(z["train"])==7993 and z["sequence"]==p["orders"][order]
    assert math.isfinite(r["elapsed"]) and r["elapsed"]>0
    grid={}
    step=0
    for t,row in enumerate(r["stages"]):
        assert row["stage"]==t+1 and row["epochs"]==15 and len(row["all"])==t+1
        assert row["steps"]==15*((z["train"][t]+31)//32)
        assert row["peak"]>0 and row["secs"]>0 and row["history"]>0
        assert row["rates"]==([5e-5,5e-5,5e-6] if base else [5e-5])
        if not base:
            start=0 if arm=="restart" else step
            assert row["start_step"]==start and row["end_step"]==start+row["steps"]
            assert row["params"]==11180103 and row["objects"]==62
            assert 0<=row["gram"]<.001 and math.isfinite(row["first_norm"]) and row["first_norm"]>0
            assert row["tick"]==(row["end_step"] if arm=="response" else None)
        step+=row["steps"]
        for j,a in enumerate(row["all"]):
            n=z["tests"][j]
            h=round(a*n)
            assert 0<=h<=n and abs(h/n-a)<1e-7
            grid[t,j]=h,n
    assert step==3780
    final=[grid[3,j][0]/grid[3,j][1]for j in range(4)]
    m=r["metrics"]
    assert abs(mean(final)-m["cl/avg_acc"])<1e-7
    assert abs(mean(final)-r['stages'][-1]['ap'])<1e-7
    assert abs(sum(grid[3,j][0]for j in range(4))/1998-m["final/acc_full"])<1e-7
    af=[]
    for j in range(3):
        ref=m[f"final/best_ever_t{j}"]
        assert max(grid[t,j][0]/grid[t,j][1]for t in range(j,4))<=ref+1e-7 and ref<=1
        af.append(ref-final[j])
        assert abs(af[-1]-m[f"final/forgetting_t{j}"])<1e-7
    assert abs(mean(af)-m["cl/forgetting"])<1e-7 and abs(mean(af)-r["stages"][-1]["af"])<1e-7
    return grid


def baseline(p,order,seed):
    f=p["base_rows"][order*2+seed]
    r=load(archive/"results"/f"run-{f}.json")
    cells(r,p,order,seed,"fogo")
    return r


def verify(i,path,p=None):
    p=p or validate()
    order,seed,arm=p["jobs"][i]
    r=load(path)
    assert r["version"]==379 and r["row"]==i and r["gpu"]==p["device"]
    assert r["info"]==baseline(p,order,seed)["info"]
    cells(r,p,order,seed,arm)
    for j in range(i-i%3,i):
        prev=load(out/f"run-{j}.json")
        u,v=prev["stages"][0],r["stages"][0]
        assert math.isclose(u["first_norm"],v["first_norm"],rel_tol=1.e-6,abs_tol=1.e-7)
        if prev["rule"]!="response" and arm!="response":
            assert u["all"]==v["all"],"plain Adam differs before first reset"
    return r
