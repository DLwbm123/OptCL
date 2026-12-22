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
        assert a["optimizer_history"]==b["optimizer_history"]+c["chart_bytes"]
        if t==1:
            previous=set()
            fitted=[]
        rows_by_id={v[0]:dict(zip(c["chart_fields"],v,strict=True)) for v in c["chart"]}
        assert set(rows_by_id)==previous
        for raw in c["fit"]:
            d=dict(zip(c["fit_fields"],raw,strict=True))
            assert all(math.isfinite(x) for x in raw)
            idx=d["index"]
            assert d["steps"]==a["steps"] and d["used"]==int(idx in previous)
            if d["trusted"]:
                assert d["bsq"]>0 and d["energy"]>0 and 0<=d["held"]<d["energy"]
                assert d["common"]<=.002*d["energy"] and d["bsum"]<=.002*d["bsq"]
                assert d["error"]<=1.e-6
                previous.add(idx)
            fitted.append(dict(task=t,**d))
        assert c["chart_bytes"]==4*sum(c["prior_stats"][idx][1] for idx in previous)
        for d in rows_by_id.values():
            assert all(math.isfinite(v) for v in d.values())
            assert 0<=d["active"]<=d["accept"]<=d["count"]==a["steps"]
            assert d["peak_error"]<=r["parameters"]["chart_tol"]+1.e-7
            assert max(d["peak_uphill"],d["peak_radius"],d["peak_charge"])<=.001
            rows.append(dict(task=t,**d))
    write(here/"results","fitted",fitted)
    return rows


if __name__=="__main__":
    scores=report(here)
    readout(here)
    dst=here/"results"
    ref=load(here.parent/"matrix_split_v230"/"results"/"run-0.json")
    r=load(dst/"run-0.json")
    rows=audit_run(r,ref)
    write(dst,"chart",rows)
    vals=summary(ref,transitions(ref))
    write(dst,"against_split",[{k:scores[0][k]-v for k,v in vals.items()}])
