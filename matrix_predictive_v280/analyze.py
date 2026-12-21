"""Audit complete trajectories before reporting."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_stream_v229.analyze import report,write,load
from matrix_split_v230.geometry import readout
import math


def audit(s,stage):
    c=s["checks"]
    rows=[]
    assert len(c["predict"])==(c["blocks"] if stage>1 else 0)
    for i,x in enumerate(c["predict"]):
        d=dict(zip(c["predict_fields"],x,strict=True))
        assert d["count"]==s["steps"] and all(math.isfinite(v) for v in x)
        assert .25*d["count"]<=d["scale"]<=d["count"]
        assert 0.<=d["available"]<=d["count"]-1.
        assert .06249*d["original_sq"]<=d["scaled_sq"]<=1.0001*d["original_sq"]
        assert 0<=d["previous"]<=d["available"]+.01
        assert d["max_kkt"]<.001 and d["max_relative"]<.001 and d["max_uphill"]<.001
        rows.append(dict(stage=stage,index=i,**d))
    return rows

if __name__ == "__main__":
    report(here)
    readout(here)
    r=load(here/"results"/"run-0.json")
    q=load(here.parent/"matrix_split_v230"/"results"/"run-0.json")
    assert r["job"]==q["job"] and r["stages"][0]["grid"]==q["stages"][0]["grid"]
    data=[row for i,s in enumerate(r["stages"],1) for row in audit(s,i)]
    write(here/"results","predict",data)
