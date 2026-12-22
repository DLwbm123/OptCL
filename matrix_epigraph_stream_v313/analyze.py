"""Audit complete trajectories before reporting."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_stream_v229.analyze import report,write,load
from matrix_trajectory_v228.fixed_groups import summary,transitions
from matrix_split_v230.geometry import readout
import math
from matrix_epigraph_v312.analyze import radius_from_peaks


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
        assert len(c["epigraph"])==(22 if t>1 else 0)
        for j,v in enumerate(c["epigraph"]):
            d=dict(zip(c["epigraph_fields"],v,strict=True))
            assert d["count"]==a["steps"] and all(math.isfinite(x) for x in v)
            assert 0.<=d["history_weight"]<=d["count"] and 0.<=d["accepted"]<=d["count"]
            d["bound_version"]=c.get("epigraph_bound_version",1)
            d["certified_total"]=radius_from_peaks(c,d)
            passed=(max(d[k] for k in ("certified_total","peak_uphill","peak_excess"))<=.001
                    and d["accepted"]>=.99*d["count"])
            rows.append(dict(task=t,index=j,**d,passed=int(passed)))
    return rows


if __name__=="__main__":
    scores=report(here)
    readout(here)
    dst=here/"results"
    ref=load(here.parent/"matrix_split_v230"/"results"/"run-0.json")
    r=load(dst/"run-0.json")
    rows=audit_run(r,ref)
    write(dst,"epigraph",rows)
    vals=summary(ref,transitions(ref))
    write(dst,"against_split",[{k:scores[0][k]-v for k,v in vals.items()}])
