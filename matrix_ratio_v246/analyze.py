"""Check the transfer stream and compare same-order trajectories."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_transfer_v231.analyze import report
from matrix_split_v230.geometry import readout
from matrix_stream_v229.analyze import load,write

if __name__=="__main__":
    report(here)
    readout(here)
    rows = []
    for i,job in enumerate(load(here/"plan.json")["jobs"]):
        r = load(here/"results"/f"run-{i}.json")
        for s in r["stages"]:
            c = s["checks"]
            v = c["allocation"]
            work = c["totals"]["work"]
            err = abs(v["assigned_structured"]+v["work_free"]-work)/max(1.e-12,work)
            assert err<1.e-3
            rows.append(dict(row=i,task=s["stage"],**v,realized=work,rel_error=err,mean_gain=v["gain"]/s["steps"]))
    write(here/"results","allocation",rows)
