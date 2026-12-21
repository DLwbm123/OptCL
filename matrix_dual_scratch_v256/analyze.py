"""Audit complete trajectories before reporting."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_stream_v229.analyze import report
from matrix_stream_v229.analyze import load,write
from matrix_split_v230.geometry import readout
from matrix_trajectory_v228.fixed_groups import transitions,summary
import math

if __name__ == "__main__":
    report(here)
    readout(here)
    out = here/"results"
    ref = load(here.parent/"matrix_split_v230"/"results"/"run-0.json")
    r = load(out/"run-0.json")
    assert r["job"]==ref["job"]
    assert r["parameters"]==load(here.parent/"matrix_dual_v244"/"plan.json")["parameters"][0]
    records = []
    for t,s in enumerate(r["stages"]):
        c = s["checks"]
        if t:
            assert not c.get("dual")
        assert all(x[3]==1. for x in c["prior_stats"])
        for line in c.get("dual",[]):
            a = dict(zip(c["dual_columns"],line,strict=True))
            assert all(math.isfinite(x) for x in line)
            assert 0.<=a["gate"]<=1420.01
            records.append(dict(task=t+1,**a))
    assert len(records)==22
    write(out,"dual",records)
    a,b = (summary(q,transitions(q)) for q in (r,ref))
    write(out,"against_split",[{k:a[k]-b[k] for k in a}])
