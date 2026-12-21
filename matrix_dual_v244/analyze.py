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
    out = here/"results"
    records = []
    for i,job in enumerate(load(here/"plan.json")["jobs"]):
        r = load(out/f"run-{i}.json")
        for s in r["stages"]:
            c = s["checks"]
            for line in c.get("dual",[]):
                assert all(math.isfinite(x) for x in line)
                a = dict(zip(c["dual_columns"],line,strict=True))
                k = int(a["index"])
                assert c["prior_stats"][k][3]>.5 and 0.<=a["gate"]<=540.01
                assert 0<=a["boundary"]<=540 and 0<=a["corrections"]<=540
                records.append(dict(row=i,task=s["stage"],**a))
    if records:
        write(out,"dual",records)
