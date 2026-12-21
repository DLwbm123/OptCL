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
        assert len(c["pairs"])==len(keep)
        for i,a,b,on in c["observed"]:
            assert all(math.isfinite(x) for x in (a,b))
            assert on==int(b>0. and a<=r["parameters"]["threshold"]*b)
            assert t==1 and i not in keep
            if on:
                keep[i]=None
            seen.append(dict(task=t,index=i,common=a,energy=b,enabled=on))
        for raw in c["pairs"]:
            d = dict(zip(c["pair_fields"],raw,strict=True))
            assert all(math.isfinite(x) for x in raw) and d["count"]==s["steps"]
            idx = d["index"]
            assert idx in keep and 0<=d["active"]<=s["steps"]
            assert 0.<=d["accepted"]<=s["steps"]
            assert d["after"]<=1.001*d["before"]+1.e-6
            assert keep[idx] is None or abs(keep[idx]-d["initial"])<1.e-5
            assert max(d["peak_error"],d["peak_violation"],d["peak_excess"])<.001
            assert 0<=d["lost"]<=d["pairs"]
            assert d["new_work"]>=r["parameters"]["retain"]*d["old_work"]-1.e-5
            assert d["start_sum"]>=0. and d["damage"]>=0.
            keep[idx]=d["final"]
            rows.append(dict(task=t,**d))
    return seen,rows

if __name__ == "__main__":
    scores = report(here,separate_counts={0:(2054,2055)})
    readout(here)
    out = here/"results"
    ref = load(here.parent/"matrix_split_v230"/"results"/"run-0.json")
    r = load(out/"run-0.json")
    seen,rows = records(r,ref)
    write(out,"eligibility",seen)
    if rows:
        write(out,"pairs",rows)
    old = summary(ref,transitions(ref))
    write(out,"against_split",[{k:scores[0][k]-v for k,v in old.items()}])
