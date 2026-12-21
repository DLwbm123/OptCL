"""Check the transfer stream and compare same-order trajectories."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_transfer_v231.analyze import report
from matrix_split_v230.geometry import readout
from matrix_transfer_v231.analyze import metrics,read,write
import math


def analyze(folder,ref="matrix_competition_v257"):
    out = folder/"results"
    records,deltas = [],[]
    for i,params in enumerate(read(folder/"plan.json")["parameters"]):
        r = read(out/f"run-{i}.json")
        other = read(folder.parent/ref/"results"/f"run-{i}.json")
        assert all(r[k]==other[k] for k in ("model","order","sequence","seed","split"))
        assert all(s[k]==a[k] for s,a in zip(r["stages"],other["stages"],strict=True)
                   for k in ("total","state","nparam","steps","frozen"))
        b = metrics(other)
        deltas.append(dict(row=i,**{k:x-b[k] for k,x in metrics(r).items()}))
        for t,s in enumerate(r["stages"],1):
            c = s["checks"]
            assert c["context"]==[1.] and len(c["response"])==len(c["row_stats"])==len(c["dual"])==1
            d = dict(zip(c["row_fields"],c["row_stats"][0],strict=True))
            assert all(math.isfinite(x) for x in d.values())
            assert 0.<=d["accepted"]<=d["count"]==540
            assert d["peak_bound"]<=params["row_tolerance"]+1.e-7
            assert max(d["peak_violation"],d["peak_common"],c["response"][0][-1])<.001
            records.append(dict(row=i,task=t,exposure=c["response"][0][0],max_uphill=c["response"][0][-1],
                                final_norm=c["dual"][0][7],**d))
    write(out,"row_balls",records)
    write(out,"against_original",deltas)

if __name__=="__main__":
    report(here)
    readout(here)
    analyze(here)
