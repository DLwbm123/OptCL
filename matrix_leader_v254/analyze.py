"""Check the transfer stream and compare same-order trajectories."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_transfer_v231.analyze import report
from matrix_split_v230.geometry import readout
from matrix_stream_v229.analyze import write,load
from matrix_transfer_v231.analyze import metrics
import math

if __name__=="__main__":
    report(here)
    readout(here)
    p = load(here/"plan.json")
    out = here/"results"
    ref = load(here.parent/"matrix_dual_v244"/"results"/"run-0.json")
    details,pairs = [],[]
    for i,job in enumerate(p["jobs"]):
        r = load(out/f"run-{i}.json")
        assert all(r[k]==ref[k] for k in ("model","split","order","seed","sequence"))
        a,b = metrics(r),metrics(ref)
        pairs.append(dict(row=i,rule=r["rule"],**{k:a[k]-b[k] for k in a}))
        for s,t in zip(r["stages"],ref["stages"],strict=True):
            assert all(s[k]==t[k] for k in ("total","steps","nparam","frozen"))
            c = s["checks"]
            for line,z in zip(c["leader"],c["dual"],strict=True):
                assert all(math.isfinite(v) for v in line+z)
                d = dict(zip(c["leader_fields"],line,strict=True))
                q = dict(zip(c["dual_columns"],z,strict=True))
                assert d["peak_norm_gap"]<1.e-4 and d["peak_uphill"]<1.e-3
                if p["parameters"][i]["fixed"]:
                    assert d["peak_angle_gap"]<1.e-4
                details.append(dict(row=i,task=s["stage"],**d,**q))
    write(out,"leader",details)
    write(out,"against_original",pairs)
