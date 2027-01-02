"""The protocol and integer counts can be checked without image files or torch."""
import json
import math
from pathlib import Path
from statistics import mean

here=Path(__file__).resolve().parent
out=here/"results"
old=here.parent/"matrix_independent_v380"
train=[3484,1942,3489,3550]
test=[873,485,876,889]
names=["Real World","Art","Clipart","Product"]
seeds=[732421,732437,732449,732461,732473,732491,732509,732521]
orders=[[(i+j)%4 for j in (0,1,3,2)] for i in range(4)]
models=["resnet","deit"]
arms=["continuous","response"]


def jobs():
    queue=[]
    for i,s in enumerate(seeds):
        modes=[0,1,2,3,-1]
        for j in range(5):
            order=modes[(i+j)%5]
            for k in range(2):
                model=models[(i+j+k)%2]
                for n in range(2):
                    queue.append([s,order,model,arms[(i+j+n)%2]])
    return queue


def load(f):
    return json.loads(f.read_text())


def validate():
    p=load(here/"plan.json")
    q=load(old/"plan.json")
    assert __debug__ and p["version"]==385 and p["frozen"] and p["dataset"]=="Office-Home"
    assert p["domains"]==names==q["domains"] and p["seeds"]==seeds and p["orders"]==orders
    assert p["jobs"]==jobs() and len(set(map(tuple,jobs())))==160
    assert len(set(pair for x in orders for pair in zip(x,x[1:])))==12
    assert all(len(set(col))==4 for col in zip(*orders))
    assert p["lr"]==q["lr"]==.00005 and p["gain"]==q["gain"]==.05395185521001596
    assert p["rule_revision"]==q["rule_revision"] and p["device"]==4
    assert p["train"]==train and p["test"]==test and p["memory_fraction"]==.1
    assert p["epochs"]==15 and p["batch_size"]==128 and p["resolution"]==224
    assert p["transition"]==.1 and p["clip"]==1 and p["bn"]=="fixed" and p["amp"]=="bf16"
    assert p["max_seconds"]==32400 and p["cap_bytes"]==2_000_000_000
    assert not set(seeds).intersection(load(here.parent/"matrix_external_v381/plan.json")["seeds"])
    return p


def prerequisite():
    return {"seeds":validate()["seeds"]}


def positions(o):
    if o==-1:
        cuts=[12465*k for k in (1,5,10,15)]
    else:
        cuts=[15*sum(train[d] for d in orders[o][:k]) for k in (1,2,3,4)]
    return [round(z/128) for z in cuts[:-1]]+[math.ceil(cuts[-1]/128)]


def verify(i,path,p=None):
    p=p or validate()
    seed,o,m,a=p["jobs"][i]
    r=load(path)
    assert r["row"]==i and r["job"]==[seed,o,m,a] and r["version"]==385
    assert r["steps"]==1461 and r["samples"]==186975 and r["gpu"]==4
    assert r["params"]==(11209857 if m=="resnet" else 5536961)
    assert r["objects"]==(62 if m=="resnet" else 152)
    assert r["history"]>0 and r["elapsed"]>0 and r["peak"]>0 and 0<=r["max_gram"]<.001
    assert r["tick"]==(1461 if a=="response" else None)
    assert 0<r["first_grad"]<=1.001 and 0<r["head_grad"]<=1.001
    assert 0<r["flips"]<r["samples"] and 0<r["online_hits"]<=r["samples"]
    assert r["histogram"]==[15*n for n in train] and r["test"]==test
    seq=orders[o] if o>=0 else list(range(4))
    assert len(r["stages"])==4 and r["order"]==seq
    cut=positions(o)
    for j,t in enumerate(r["stages"]):
        assert t["step"]==cut[j] and t["samples"]==min(t["step"]*128,186975)
        assert t["test_domains"]==(seq[:j+1] if o>=0 else seq)
        assert t["loss"]>=0 and math.isfinite(t["loss"])
        assert len(t["hits"])==len(t["test_domains"])
        for h,d in zip(t["hits"],t["test_domains"]):
            assert isinstance(h,int) and 0<=h<=test[d]
    if o>=0:
        assert len(r["mixed"])==3
        for j,counts in enumerate(r["mixed"]):
            u,v=seq[j:j+2]
            left,right=round(1.5*train[u]),round(1.5*train[v])
            assert counts[0]+counts[1]==left and counts[2]+counts[3]==right
            assert counts[1]==counts[2] and min(counts)>0
    else:
        assert r["mixed"]==[]
    if i%2:
        first=load(out/f"run-{i-1}.json")
        assert first["job"][:3]==r["job"][:3] and first["job"][-1]!=a
        for k in ("flips","histogram","mixed","order","test"):
            assert r[k]==first[k]
        for k in ("first_grad","head_grad"):
            assert math.isclose(r[k],first[k],rel_tol=1.e-6,abs_tol=1.e-7)
    return r
