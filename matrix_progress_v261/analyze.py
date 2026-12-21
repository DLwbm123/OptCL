"""Audit complete trajectories before reporting."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_stream_v229.analyze import report
from matrix_stream_v229.analyze import write,load
from matrix_trajectory_v228.fixed_groups import summary,transitions
from matrix_split_v230.geometry import readout
import math

if __name__ == "__main__":
    report(here)
    readout(here)
    out = here/"results"
    cur = load(out/"run-0.json")
    ref = load(here.parent/"matrix_split_v230"/"results"/"run-0.json")
    assert ref["job"]==cur["job"] and ref["stages"][0]["grid"]==cur["stages"][0]["grid"]
    rows = []
    for j,s in enumerate(cur["stages"],1):
        c = s["checks"]
        assert len(c.get("progress",[]))==(22 if j>1 else 0)
        for i,line in enumerate(c.get("progress",[])):
            d = dict(zip(c["progress_fields"],line,strict=True))
            assert all(math.isfinite(q) for q in line)
            assert 0<=d["rotated"]<=d["count"]==1420
            assert d["target"]>=d["reference"]-.0001
            assert max(d["max_gap"],d["max_shortfall"])<.001
            rows.append(dict(task=j,index=i,**d))
    write(out,"progress",rows)
    a,b = (summary(r,transitions(r)) for r in (cur,ref))
    write(out,"against_split",[{k:a[k]-b[k] for k in a}])
