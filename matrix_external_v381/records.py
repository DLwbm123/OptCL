"""Validate every training trajectory and every reused pairing without loading torch."""
import json
import math
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_independent_v380 import check as prior
from matrix_independent_v380.check import archive, load, hits

out=here/"results"
arms=("sign","reset","response","continuous","fogo")
old=prior.validate()


def validate():
    plan=load(here/"plan.json")
    assert __debug__ and plan["version"]==381 and plan["seeds"]==list(range(5))
    assert plan["max_seconds"]==57600 and plan["cap_bytes"]==2_000_000_000
    assert plan["comparators"]==["sign","reset","continuous","fogo"]
    assert plan["fresh"]==[2,3,4]
    for k,v in old.items():
        if k not in ("version","jobs","seeds","max_seconds","cap_bytes"):
            assert plan[k]==v,k
    assert len(plan["jobs"])==57
    expected=[]
    for z,s in enumerate([2,0,3,1,4]):
        for o in range(3):
            block=arms if s>=2 else arms[:2]
            k=(3*z+o)%len(block)
            expected.extend([[o,s,b] for b in block[k:]+block[:k]])
    assert plan["jobs"]==expected
    return plan


def saved():
    for i,(o,s,a) in enumerate(old["jobs"]):
        if a in arms:
            yield (o,s,a),prior.verify(i,prior.out/f"run-{i}.json",old)


def prerequisite():
    data=dict(saved())
    assert len(data)==18
    return {"seeds":old["seeds"],"reused":len(data)}


def cells(r,plan,order,seed,arm):
    assert r["rule"]==arm and arm in arms
    if arm in ("sign","reset"):
        assert r["control"]==arm and r["profile"] is None
        # These controls must meet all the continuous response arm invariants.
        return prior.cells(dict(r,rule="response"),plan,order,seed,"response")
    return prior.cells(r,plan,order,seed,arm)


def verify(i,path,p=None):
    p=p or validate()
    o,s,a=p["jobs"][i]
    r=load(path)
    assert r["version"]==381 and r["row"]==i and r["gpu"]==p["device"]
    cells(r,p,o,s,a)
    assert sum(x["steps"] for x in r["stages"])==5865
    assert sum(r["info"]["train"])==12465 and sum(r["info"]["tests"])==3123
    previous=[]
    if s<2:
        j=old["jobs"].index([o,s,"response"])
        previous.append(load(prior.out/f"run-{j}.json"))
    for j,(u,v,_) in enumerate(p["jobs"][:i]):
        if (u,v)==(o,s):
            previous.append(load(out/f"run-{j}.json"))
    for other in previous:
        assert r["info"]==other["info"]
        if "fogo" not in (other["rule"],a):
            for name in ("first_norm","head_norm"):
                assert math.isclose(r["stages"][0][name],other["stages"][0][name],
                                    rel_tol=1.e-6,abs_tol=1.e-7)
    return r
