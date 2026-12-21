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
    report(here)
    readout(here)
    rows = []
    for i,job in enumerate(load(here/"plan.json")["jobs"]):
        r = load(here/"results"/f"run-{i}.json")
        for t,s in enumerate(r["stages"],1):
            c = s["checks"]
            for j,line in enumerate(c["signed"]):
                assert all(math.isfinite(v) and v>=0. for v in line)
                d = dict(zip(c["signed_columns"],line,strict=True))
                assert d["omitted_peak"]<=d["omitted_mass"]+1.e-7
                assert d["violation"]<=1.e-3
                assert abs(c["prior_stats"][j][-1]-c["prior_stats"][j][-2])<1.e-5
                rows.append(dict(row=i,task=t,block=j,**d))
    write(here/"results","signed",rows)
