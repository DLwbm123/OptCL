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
        assert c["endpoint_clock"]==a["steps"] and c["before_readout"]
        assert len(c["segment"])==(0 if t==1 else c["blocks"])
        for j,v in enumerate(c["segment"]):
            d=dict(zip(c["segment_fields"],v,strict=True))
            assert [d["m"],d["n"]]==c["prior_stats"][j][:2]
            assert all(math.isfinite(x) for x in v)
            peak=max(d[k] for k in ("bound","excess","increase"))
            assert d["accepted"]==int(peak<=r["parameters"]["endpoint_tolerance"])
            assert 0.<=d["radius"]<=min(d["length"],d["contrast"])+1.e-12
            assert d["cosine"]>=-1.e-12 and d["cosine"]<=1.+1.e-12
            if d["accepted"]:
                assert d["moved"]<=d["radius"]+d["length"]*d["excess"]+1.e-12
                check=d["old_at_end"]+d["new_at_end"]+d["moved"]**2
                assert math.isclose(check,d["cost"],abs_tol=1.e-10,rel_tol=1.e-9)
            else:
                assert d["moved"]==0.
            rows.append(dict(task=t,index=j,**d,ratio=d["moved"]/max(1.e-30,d["length"])))
    return rows


if __name__=="__main__":
    scores=report(here)
    readout(here)
    dst=here/"results"
    ref=load(here.parent/"matrix_split_v230"/"results"/"run-0.json")
    r=load(dst/"run-0.json")
    rows=audit_run(r,ref)
    write(dst,"segment",rows)
    vals=summary(ref,transitions(ref))
    write(dst,"against_split",[{k:scores[0][k]-v for k,v in vals.items()}])
