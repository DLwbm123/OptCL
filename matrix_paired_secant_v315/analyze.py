"""Audit complete trajectories before reporting."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_stream_v229.analyze import report,write,load
from matrix_trajectory_v228.fixed_groups import summary,transitions
from matrix_split_v230.geometry import readout
import math


def audit_run(r,ref):
    assert r["job"]==ref["job"] and r["recipe"]==ref["recipe"]
    assert r["stages"][0]["grid"]==ref["stages"][0]["grid"]
    rows=[]
    for t,(a,b) in enumerate(zip(r["stages"],ref["stages"],strict=True),1):
        assert all(a[k]==b[k] for k in ("draws","stored_groups","lr","rates","steps","epochs"))
        c=a["checks"]
        assert a["optimizer_history"]==b["optimizer_history"]
        assert c["context"]==[0.] and not c.get("dual")
        assert all(line[3]==1. for line in c["prior_stats"])
        assert len(c["secants"])==22
        for j,v in enumerate(c["secants"]):
            d=dict(zip(c["secant_fields"],v,strict=True))
            assert d["index"]==j and d["ready"]==1 and all(math.isfinite(x) for x in v)
            assert all(0<=d[k]<=1.00001 for k in ("weight","position","gradient","ratio"))
            if d["min_product"]<=0:
                assert d["weight"]==0.
            for pos,side in enumerate(("left_","right_"),4):
                assert abs(d[side+"mass"]-c["prior_stats"][j][pos])<1.e-6
                assert min(d[side+"matched"],d[side+"tail"],d[side+"change"])>=0.
            passed=max(d[side+field] for side in ("left_","right_")
                       for field in ("gap","trace_error"))<1.e-5
            rows.append(dict(task=t,**d,passed=int(passed)))
    return rows


if __name__=="__main__":
    scores=report(here)
    readout(here)
    dst=here/"results"
    ref=load(here.parent/"matrix_split_v230"/"results"/"run-0.json")
    r=load(dst/"run-0.json")
    rows=audit_run(r,ref)
    write(dst,"secants",rows)
    vals=summary(ref,transitions(ref))
    write(dst,"against_split",[{k:scores[0][k]-v for k,v in vals.items()}])
