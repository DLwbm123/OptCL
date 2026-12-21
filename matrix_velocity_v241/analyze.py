"""Audit complete trajectories before reporting."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_stream_v229.analyze import report
from matrix_stream_v229.analyze import write,load
from matrix_split_v230.geometry import readout
import math

if __name__ == "__main__":
    # These are the original, distinct counts of the two evaluation loaders.
    report(here,separate_counts={0:(1944,1945)})
    readout(here)
    rows = []
    p = load(here/"plan.json")
    for i,job in enumerate(p["jobs"]):
        r = load(here/"results"/f"run-{i}.json")
        for t,s in enumerate(r["stages"],1):
            c = s["checks"]
            assert len(c["velocity"])==c["blocks"]
            for j,line in enumerate(c["velocity"]):
                assert all(math.isfinite(z) for z in line)
                v = dict(zip(c["velocity_columns"],line,strict=True))
                assert c["prior_stats"][j][3]==1.
                assert .25-1.e-5<=v["multiplier"]/c["steps"]<=1.00001
                rows.append(dict(row=i,task=t,block=j,**v))
    write(here/"results","velocity",rows)
