"""Check the transfer stream and compare same-order trajectories."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_transfer_v231.analyze import report
from matrix_split_v230.geometry import readout
from matrix_transfer_v231.analyze import metrics
from matrix_stream_v229.analyze import load,write
import math

if __name__=="__main__":
    report(here)
    readout(here)
    out = here/"results"
    records,diffs = [],[]
    for i,params in enumerate(load(here/"plan.json")["parameters"]):
        r = load(out/f"run-{i}.json")
        ref = load(here.parent/"matrix_dual_v244"/"results"/f"run-{i}.json")
        assert all(r[k]==ref[k] for k in ("sequence","model","order","seed","split"))
        a,b = metrics(r),metrics(ref)
        diffs.append(dict(row=i,**{k:a[k]-b[k] for k in a}))
        for s in r["stages"]:
            q = s["checks"]
            assert len(q["dual"])==len(q["rotation"])==1
            assert all(math.isfinite(x) for x in q["dual"][0]+q["rotation"][0])
            d = dict(zip(q["rotation_fields"],q["rotation"][0],strict=True))
            e = dict(zip(q["dual_columns"],q["dual"][0],strict=True))
            assert 0.<=d["accepted"]<=d["active"]==540.
            assert d["peak_bound"]<=params["accuracy"]+1.e-8 and d["peak_defect"]<=.500001
            records.append(dict(row=i,stage=s["stage"],**d,**e))
    write(out,"rotation",records)
    write(out,"against_original",diffs)
