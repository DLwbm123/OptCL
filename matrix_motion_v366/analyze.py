"""Rebuild the matched directional diagnostic and preserve all earlier controls."""
from pathlib import Path
from collections import defaultdict
from statistics import mean
import json
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_validation_v365 import analyze as parent
from matrix_validation_v365.explain import decompose
from matrix_motion_v366.study import validate

out=here/"results"


def getall(partial=False):
    p=validate()
    source=parent.validate()
    assert source["seeds"]==p["seeds"]
    assert all(p[k]==source[k] for k in ("split","batch_size","resolution","epochs","lr_matrix"))
    prev,cells0=parent.get(source)
    new,cells1=parent.get(p,partial=partial,resultdir=out)
    for seq,label in ((prev,"v365"),(new,"v366")):
        for r in seq.values():
            r["source"]=label
    for seq,label in ((cells0,"v365"),(cells1,"v366")):
        for r in seq:
            r["source"]=label
    assert not set(prev)&set(new)
    return {**prev,**new},cells0+cells1


def check(diffs):
    vals={(r["group"],r["candidate"],r["control"],r["metric"]):r for r in diffs
          if r["order"] in ("both",0)}
    def d(g,a,b,k="ap"):
        return vals[g,a,b,k]["delta"]
    groups=("transformer","cnn")
    flags={}
    for a in ("segment","length","quadrature","weak","small"):
        checks={g:d(g,a,"none")>0 and d(g,a,"none","old")>0 and d(g,a,"none","last")>=-1.
                for g in groups}
        checks.update(mixed=d("mixed",a,"none")>=-.5,
                      retained_ap=all(d(g,a,"window")>=-.5 for g in groups),
                      plasticity=d("transformer",a,"window","last")>=1.)
        checks["all_conditions"]=all(checks.values())
        flags[a]=checks
    t="transformer"
    direction=(d(t,"segment","length")>0 and d(t,"segment","length","last")>0 and
               vals[t,"segment","length","ap"]["positive"]>=4 and d("cnn","segment","length")>=0)
    return dict(conditions=flags,direction=direction,confirm=direction and flags["segment"]["all_conditions"])


def diagnostics(plan):
    raw=[]
    for i,job in enumerate(plan["jobs"]):
        model,o,s,a=job
        if a in ("weak","small"):
            continue
        f=json.loads((out/f"run-{i}.json").read_text())
        d=f["diagnostics"]
        assert d["events"]==(52 if model=="transformer" else 21)*((f["tick"]-40)//5)
        if a=="segment":
            assert 0<=d["remaining_work"]<=d["opposing_work"]+1e-7
        raw.append(dict(row=i,group=model if o else "mixed",order=o,seed=s,arm=a,**d,
                        release_fraction=d["opposing"]/d["events"],
                        saturated_fraction=d["saturated"]/d["events"],
                        remaining_fraction=d["remaining_work"]/max(d["opposing_work"],1e-20),
                        squared_ratio=d["applied_sq"]/max(d["original_sq"],1e-20)))
    parent.write(out/"diagnostics.csv",raw)


def main():
    p=validate()
    tests=json.loads((out/"math.json").read_text())
    assert tests["zero_cap"]==tests["resume"]==0 and tests["kkt"]<1e-9 and tests["length_error"]<1e-9
    rows,cells=getall()
    assert len(rows)==240 and len(cells)==2640
    arms=("segment","length","quadrature","weak","small")
    pairs=[(a,b) for a in arms for b in ("none","window","adam")]
    pairs+=[("segment",b) for b in arms[1:]]
    seeds,diffs=parent.compare(rows,p["seeds"],{g:pairs for g in ("transformer","cnn","mixed")})
    for filename,data in [("runs",list(rows.values())),("counts",cells),("summary",parent.summaries(rows)),
                          ("seed_differences",seeds),("contrasts",diffs)]:
        parent.write(out/(filename+".csv"),data)
    diagnostics(p)
    decompose(here,"segment")
    result=check(diffs)
    (out/"decision.json").write_text(json.dumps(result,indent=2)+"\n")
    print("decision",result)


if __name__=="__main__":
    main()
