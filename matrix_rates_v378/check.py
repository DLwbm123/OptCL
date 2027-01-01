"""Verify metadata and freeze the mean-accuracy choices using calibration data only."""
from pathlib import Path
from collections import Counter
from fractions import Fraction
import csv
import json
import math
import os

here = Path(__file__).resolve().parent
out = here/"results"
parent = here.parent/"matrix_balanced_v375"
source = here.parent/"transfer_matrix_v169"
models = ("transformer","cnn")
arms = ("adam","identity")
views = ("raw","ema100","ema300")
domains = ["art_painting","photo","cartoon","sketch"]
sizes = dict(train=[1311,1067,1498,2514], cal=[163,135,189,316],
             decision=[164,135,188,313])
totals = {k:dict(zip(domains,n)) for k,n in sizes.items()}
units = {x:(n+127)//128 for x,n in totals["train"].items()}
rates = [5e-5,1.5e-5,1.5e-4]
ncal = 180


def load(path):
    return json.loads(path.read_text())


def validate():
    p = load(here/"plan.json")
    base = load(parent/"plan.json")
    assert __debug__ and p["version"] == 378 and p["frozen"] and p["parent"]==375
    assert p["rates"] == rates and p["views"] == list(views)
    assert p["resolution"]==96 and p["batch_size"]==128 and p["epochs"]==15
    assert p["constant"]==.05395185521001596 and p["memory_fraction"]==.1
    assert len(set(p["seeds"]))==8 and len(set(p["cal"]))==3 and not set(p["seeds"])&set(p["cal"])
    for k in ("orders","mixed_order","seeds","constant","epochs","batch_size","resolution"):
        assert p[k]==base[k]
    assert len(p["jobs"])==660 and p["mixed_order"]==domains
    for part, jobs, seeds in (("cal",p["jobs"][:ncal],p["cal"]),("decision",p["jobs"][ncal:],p["seeds"])):
        keys={(part,m,o,s,a,l) for m in models for o in (-1,0,1,2,3)
              for s in seeds for a in arms for l in range(3)}
        assert keys==set(map(tuple,jobs))
    return p


def check_partition():
    used=set()
    counts=Counter()
    with (source/"data/partition.csv").open() as f:
        for r in csv.DictReader(f):
            part=r["partition"]
            if part not in totals:
                continue
            idx=int(r["row_id"])
            assert idx not in used
            used.add(idx)
            counts[part,r["domain"]]+=1
    assert len(used)==7993
    assert counts==Counter({(s,d):n for s,c in totals.items() for d,n in c.items()})


def reference(job):
    part,m,o,s,arm,rate = job
    if part != "decision" or rate != 0:
        return None
    i = load(parent/"plan.json")["jobs"].index([m,o,s,arm])
    r = load(parent/"results"/f"run-{i}.json")
    assert r["job"]==[m,o,s,arm] and r["row"]==i and r["split"]==part
    return r


def verify(i,path,p=None):
    if p is None:
        p=validate()
    r=load(path)
    assert r["version"]==378 and r["device"]==4 and r["row"]==i and r["job"]==p["jobs"][i]
    part,m,o,s,a,l=r["job"]
    seq=p["orders"][o] if o>=0 else p["mixed_order"]
    assert r["sequence"]==seq and r["lr"]==rates[l] and len(r["stages"])==4
    assert r["tick"]==(780 if o>=0 else 750) and 0<=r["gram"]<.001
    assert math.isfinite(r["elapsed"]) and r["elapsed"]>0
    old=reference(r["job"])
    if old:
        assert old["sequence"]==seq and old["tick"]==r["tick"]
    for j,t in enumerate(r["stages"]):
        names=seq[:j+1] if o>=0 else seq
        assert t["total"]==[totals[part][d] for d in names]
        assert t["tick"]==(15*sum(units[x] for x in names) if o>=0 else [50,250,500,750][j])
        assert t["epoch"]==(15 if o>=0 else [1,5,10,15][j])
        assert t["peak"]>0 and set(t["hits"])==set(views)
        for hits in t["hits"].values():
            assert all(type(h)==int and 0<=h<=n for h,n in zip(hits,t["total"],strict=True))
        if old:
            u=old["stages"][j]
            assert t["tick"]==u["tick"] and t["total"]==u["total"]
            if t["hits"]["raw"]!=u["hits"]:
                raise ValueError(("anchor disagreement",i,j,u["hits"],t["hits"]["raw"]))
    return r


def select(p):
    """Pick common order-averaged rates from the first 180 distinct trajectories."""
    scores={}
    for i in range(ncal):
        item=verify(i,out/f"run-{i}.json",p)
        part,m,o,s,a,l=item["job"]
        assert part=="cal" and s in p["cal"] and s not in p["seeds"]
        st=item["stages"][-1]
        for view,ns in st["hits"].items():
            scores[m,o,s,a,l,view]=sum(Fraction(h,n) for h,n in zip(ns,st["total"],strict=True))/4
    assert len(scores)==ncal*3
    ranking=[]
    selected=[]
    for m in models:
        for a in arms:
            for scope,orders in (("seq",[0,1,2,3]),("mix",[-1])):
                grid={}
                for view in views:
                    for l in range(3):
                        val=sum(scores[m,o,s,a,l,view] for s in p["cal"] for o in orders)/(len(p["cal"])*len(orders))
                        grid[view,l]=val
                        ranking.append(dict(model=m,arm=a,source=scope,view=view,rate=l,lr=rates[l],
                                            cal_ap=float(val*100),fraction=str(val)))
                for constraint in (*views,"any"):
                    # Insertion order breaks exact ties in favor of raw, then EMA100, then EMA300.
                    eligible=[k for k in grid if constraint=="any" or k[0]==constraint]
                    view,l=max(eligible,key=grid.get)
                    selected.append(dict(model=m,arm=a,source=scope,constraint=constraint,
                                         view=view,rate=l,lr=rates[l],cal_ap=float(100*grid[view,l])))
    return dict(version=378,cal_jobs=ncal,seeds=p["cal"],choices=selected,grid=ranking)


def freeze(p):
    dest=out/"selection.json"
    decision=select(p)
    if dest.exists():
        assert load(dest)==decision
    else:
        assert not any((out/f"run-{i}.json").exists() for i in range(ncal,len(p["jobs"])))
        tmp=dest.with_suffix(".part")
        with tmp.open("w") as f:
            json.dump(decision,f,indent=2,allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp,dest)
        tmp.unlink()
    print("calibration sealed",len(decision["choices"]),flush=True)
