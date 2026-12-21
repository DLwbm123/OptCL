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
        assert c["context"]==[0.] and not c.get("dual")
        assert a["optimizer_history"]==b["optimizer_history"]+c["credit_bytes"]
        assert len(c["credits"])==22
        assert c["credit_bytes"]==sum(v[0]*v[1]*4 for v in c["credits"])
        for i,v in enumerate(c["credits"]):
            d=dict(zip(c["credit_fields"],v,strict=True))
            assert all(math.isfinite(w) for w in v) and 0<=d["coverage"]<=1.
            assert 0<=d["next_price"]<=1. and d["addition"]>=0.
            assert 0<=d["active"]<=d["steps"]==(a["steps"] if t>1 else 0)
            assert max(d[k] for k in d if k.startswith("peak_"))<.001
            rows.append(dict(task=t,index=i,**d))
    return rows


if __name__=="__main__":
    scores=report(here)
    readout(here)
    dst=here/"results"
    ref=load(here.parent/"matrix_split_v230"/"results"/"run-0.json")
    r=load(dst/"run-0.json")
    rows=audit_run(r,ref)
    write(dst,"credits",rows)
    vals=summary(ref,transitions(ref))
    write(dst,"against_split",[{k:scores[0][k]-v for k,v in vals.items()}])
