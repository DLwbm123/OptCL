"""Check the paired, one-pass miniImageNet feasibility study using counts only."""
import json
import math
from pathlib import Path
from statistics import mean

here=Path(__file__).resolve().parent
out=here/"results"
seed=781219
streams=("noise","split")
arms=("continuous","response","spin")
jobs=[["noise","continuous"],["noise","response"],["noise","spin"],
      ["split","spin"],["split","response"],["split","continuous"]]
levels=[0,.04,.08,.12,.16,.20,.24,.28,.32,.36]
source="6175ca034e56435acd82b8f17ff59f920f0bc45e"


def load(f):
    return json.loads(f.read_text())


def validate():
    p=load(here/"plan.json")
    assert __debug__ and p["version"]==387 and p["frozen"] and p["dataset"]=="miniImageNet"
    assert p["jobs"]==jobs and p["seed"]==seed and p["noise_sd"]==levels
    assert p["batch_size"]==10 and p["resolution"]==84 and p["steps"]==5000
    assert p["lr"]==.001 and p["gain"]==.05395185521001596 and p["replay"]==0 and p["sketch_seed"]==0
    assert p["rule_revision"]=="2b4ec603f886633fe5c784be6c91a7aaf0cb66a6"
    assert p["source"]==source and p["archive_version"]==1 and p["archive_size"]==1073666401
    assert p["device"]==4 and p["memory_fraction"]==.1
    assert p["max_seconds"]==7200 and p["cap_bytes"]==6_000_000_000
    assert p["spin"]=={"alpha":.05,"beta":.05} and p["weight_decay"]==0
    return p


def validate_inputs(meta):
    assert meta["version"]==1 and meta["classes"]==[64,16,20]
    assert meta["sizes"]==[812967380,203241803,254052267]
    assert meta["shape"]==[60000,84,84,3] and meta["dtype"]=="uint8"
    assert meta["verified_classes"]==100


def cells(r):
    stream,a=r["job"]
    M=10 if stream=="noise" else 20
    count=10000//M
    assert r["model"]=="Reduced-ResNet-18" and r["steps"]==5000
    assert r["train"]==50000 and r["test"]==10000 and r["seed"]==seed
    assert r["gpu"]==4 and r["epoch"]==1 and r["history"]>0 and r["peak"]>0
    assert r["params"]>0 and r["params"]<2_000_000 and r["updated"]==100
    assert r["seconds"]>0 and math.isfinite(r["seconds"])
    assert math.isfinite(r["first_loss"]) and r["first_loss"]>0
    assert math.isfinite(r["first_norm"]) and r["first_norm"]>0
    assert r["tick"]==(5000 if a=="response" else None)
    assert r["spin_steps"]==(5000 if a=="spin" else None)
    assert 0<=r["gram"]<.001 and 0<=r["online"]<=50000
    assert len(r["stages"])==M
    if stream=="split":
        assert sorted(r["label_order"])==list(range(100))
        assert 0<=r["recent_predictions"]<=9500
    else:
        assert r["label_order"] is None and r["recent_predictions"] is None
    grid={}
    for j,t in enumerate(r["stages"]):
        assert t["step"]==(j+1)*(5000//M) and t["n"]==count and len(t["hits"])==j+1
        assert math.isfinite(t["loss"]) and t["loss"]>=0
        for k,h in enumerate(t["hits"]):
            assert isinstance(h,int) and 0<=h<=count
            grid[j,k]=100*h/count
    return grid


def verify(i,path,p=None):
    p=p or validate()
    r=load(path)
    assert r["version"]==387 and r["row"]==i and r["job"]==p["jobs"][i]
    validate_inputs(r["inputs"])
    cells(r)
    if i%3:
        other=load(out/f"run-{i-i%3}.json")
        assert other["job"][0]==r["job"][0] and r["params"]==other["params"]
        assert r["label_order"]==other["label_order"]
        for k in ("first_norm","first_loss"):
            assert math.isclose(r[k],other[k],rel_tol=1.e-6,abs_tol=1.e-7)
    return r
