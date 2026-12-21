"""Check the transfer stream and compare same-order trajectories."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_transfer_v231.analyze import report
from matrix_split_v230.geometry import readout
from matrix_stream_v229.analyze import load,write
import math

if __name__=="__main__":
    report(here)
    readout(here)
    rows = []
    for i,job in enumerate(load(here/"plan.json")["jobs"]):
        r = load(here/"results"/f"run-{i}.json")
        for s in r["stages"]:
            c = s["checks"]
            use = [j for j,line in enumerate(c["prior_stats"]) if line[3]>.5 and line[0]>1]
            assert use==[line[0] for line in c.get("anchor",[])]
            for line in c.get("anchor",[]):
                assert all(math.isfinite(v) for v in line)
                z = dict(zip(c["anchor_columns"],line,strict=True))
                assert abs(z["projected"]**2-z["common"]**2-z["entry_direction"]**2)<1.e-5
                rows.append(dict(row=i,task=s["stage"],**z))
    if rows:
        write(here/"results","anchor",rows)
