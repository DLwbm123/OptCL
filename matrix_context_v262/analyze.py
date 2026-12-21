"""Check the transfer stream and compare same-order trajectories."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_transfer_v231.analyze import report
from matrix_split_v230.geometry import readout
from matrix_stream_v229.analyze import load,write
from statistics import median_low
import math

if __name__=="__main__":
    report(here)
    readout(here)
    out = here/"results"
    records = []
    for i,p in enumerate(load(here/"plan.json")["parameters"]):
        r = load(out/f"run-{i}.json")
        for s in r["stages"]:
            c = s["checks"]
            expected = min(1.,median_low(x[2] for x in c["prior_stats"])*p["prior"])
            value, = c["context"]
            assert abs(value-expected)<1.e-6
            dual = c.get("dual",[])
            assert all(math.isfinite(x) for line in dual for x in line)
            assert value>0. or len(dual)==0
            records.append(dict(row=i,stage=s["stage"],factor=value,tracked=len(dual),
                                gate=sum(x[1] for x in dual),limit=sum(x[2] for x in dual)))
    write(out,"context",records)
