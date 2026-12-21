"""Audit complete trajectories before reporting."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_stream_v229.analyze import report,write,load
from matrix_trajectory_v228.fixed_groups import summary,transitions
from matrix_split_v230.geometry import readout
import math


def records(r,reference):
    assert r["job"]==reference["job"] and r["recipe"]==reference["recipe"]
    assert r["stages"][0]["grid"]==reference["stages"][0]["grid"]
    assert all(a[k]==b[k] for a,b in zip(r["stages"],reference["stages"],strict=True)
               for k in ("draws","stored_groups","lr","rates","steps","epochs","optimizer_history"))
    seen,rows,keep = [],[],{}
    for t,s in enumerate(r["stages"],1):
        c = s["checks"]
        assert c["context"]==[0.] and not c.get("dual")
        assert len(c["gram"])==len(keep)
        for i,a,b,on in c["observed"]:
            assert all(math.isfinite(x) for x in (a,b))
            assert on==int(b>0. and a<=r["parameters"]["threshold"]*b)
            assert t==1 and i not in keep
            if on:
                keep[i]=None
            seen.append(dict(task=t,index=i,common=a,energy=b,enabled=on))
        for raw in c["gram"]:
            d = dict(zip(c["gram_fields"],raw,strict=True))
            assert all(math.isfinite(x) for x in raw) and d["steps"]==s["steps"]
            idx = d["index"]
            assert idx in keep and 0<=d["changed"]<=d["active"]<=d["valid"]<=s["steps"]
            assert keep[idx] is None or abs(keep[idx]-d["initial"])<1.e-5
            assert all(d[k]<.001 for k in d if k.startswith("peak_"))
            keep[idx]=d["final"]
            rows.append(dict(task=t,**d))
    return seen,rows

if __name__ == "__main__":
    scores = report(here)
    readout(here)
    out = here/"results"
    ref = load(here.parent/"matrix_split_v230"/"results"/"run-0.json")
    r = load(out/"run-0.json")
    seen,rows = records(r,ref)
    write(out,"eligibility",seen)
    if rows:
        write(out,"control",rows)
    proposed = load(here.parent/"matrix_contrast_gram_v274"/"results"/"run-0.json")
    assert r["parameters"]==proposed["parameters"] and r["job"]==proposed["job"]
    assert r["stages"][0]["grid"]==proposed["stages"][0]["grid"]
    main = summary(proposed,transitions(proposed))
    write(out,"turn_minus_control",[{k:v-scores[0][k] for k,v in main.items()}])
    old = summary(ref,transitions(ref))
    write(out,"against_split",[{k:scores[0][k]-v for k,v in old.items()}])
