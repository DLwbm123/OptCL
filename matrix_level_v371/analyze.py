"""Perform predeclared contrasts from complete integer trajectories only."""
import json
import math
from pathlib import Path
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_validation_v365 import analyze as parent
from matrix_validation_v365.explain import decompose
from matrix_level_v371.study import validate

out=here/"results"
arms=("level","increment","memory","origin")


def getall(partial=False):
    p=validate()
    origin=parent.validate()
    assert p["seeds"]==origin["seeds"]
    prev,c0=parent.get(origin)
    new,c1=parent.get(p,partial=partial,resultdir=out)
    for rows,cells,version in ((prev,c0,365),(new,c1,371)):
        for r in rows.values():
            r["source"]=version
        for c in cells:
            c["source"]=version
    assert not set(prev)&set(new)
    return {**prev,**new},c0+c1


def audit(p):
    stats=[]
    for i,(model,o,s,a) in enumerate(p["jobs"]):
        d=json.loads((out/f"run-{i}.json").read_text())
        v=d["diagnostics"]
        assert all(math.isfinite(x)for x in v.values())
        assert 0<=v["changed"]<=v["active"] and 0<=v["fallback"]<=v["active"]
        assert v["base_sq"]>0 and v["delta_sq"]>=0
        if a in ("level","memory"):
            assert v["length_error"]<1e-3 and v["slope_error"]<1e-3 and v["upper"]<=0
        stats.append(dict(row=i,group=model if o else "mixed",seed=s,order=o,arm=a,**v,
                     changed_rate=v["changed"]/v["active"],return_rate=v["fallback"]/v["active"],
                     relative=v["delta_sq"]/v["base_sq"]))
    parent.write(out/"diagnostics.csv",stats)


def judge(diffs,a,raw):
    data={(r["group"],r["control"],r["metric"]):r for r in diffs
          if r["candidate"]==a and r["order"] in ("both",0)}
    groups=("cnn","transformer")
    def d(g,k="ap",b="none"):
        return data[g,b,k]["delta"]
    flags={g:d(g)>0 and d(g,"old")>0 and d(g,"last")>=-1 for g in groups}
    flags["mixed"]=d("mixed")>=-.5
    flags["size"]=max(d(g,"old")for g in groups)>=1
    flags["direction"]=all(data[g,"none","ap"]["positive"]>=4 for g in groups)
    flags["performance"]=all(flags.values())
    flags["matched"]=d("mixed","ap",raw)>=-.5 and (all(d(g,"ap",raw)>0 for g in groups) or
                  all(d(g,"last",raw)>0 and d(g,"ap",raw)>=-.5 for g in groups))
    flags["criteria"]=flags["matched"] and flags["performance"]
    return flags


def main():
    p=validate()
    rows,cells=getall()
    assert len(rows)==220 and len(cells)==2440
    pairs=[(a,b) for a in arms for b in ("none","window","adam")]
    pairs+=[("level",b) for b in arms[1:]]+[("memory","origin"),("increment","origin")]
    seeds,diffs=parent.compare(rows,p["seeds"],{g:pairs for g in ("transformer","cnn","mixed")})
    for filename,data in [("runs",list(rows.values())),("counts",cells),("summary",parent.summaries(rows)),
                          ("seed_differences",seeds),("contrasts",diffs)]:
        parent.write(out/(filename+".csv"),data)
    audit(p)
    decompose(here,"level")
    result=dict(primary=judge(diffs,"level","increment"),secondary=judge(diffs,"memory","origin"))
    (out/"decision.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()
