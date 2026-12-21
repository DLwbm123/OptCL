"""Check the transfer stream and compare same-order trajectories."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_transfer_v231.analyze import report,metrics,read,write
from matrix_split_v230.geometry import readout
import math


def analyze(folder,ref="matrix_competition_v257"):
    out = folder/"results"
    rows,deltas=[],[]
    for i,params in enumerate(read(folder/"plan.json")["parameters"]):
        r=read(out/f"run-{i}.json")
        old=read(folder.parent/ref/"results"/f"run-{i}.json")
        assert all(r[k]==old[k] for k in ("model","order","seed","sequence","split"))
        assert all(s[k]==a[k] for s,a in zip(r["stages"],old["stages"],strict=True)
                   for k in ("total","nparam","steps","frozen"))
        refvals=metrics(old)
        deltas.append(dict(row=i,**{k:x-refvals[k] for k,x in metrics(r).items()}))
        for t,s in enumerate(r["stages"],1):
            c=s["checks"]
            assert c["context"]==[1.] and len(c["response"])==len(c["row_stats"])==len(c["dual"])==1
            d=dict(zip(c["row_fields"],c["row_stats"][0],strict=True))
            assert all(math.isfinite(q) for q in d.values())
            assert 0.<=d["limited"]<=d["accepted"]<=d["count"]==540
            assert d["peak_bound"]<=params["match_tolerance"]+1.e-7
            assert d["before"]<=d["after"]+.01<=d["count"]+.02
            assert max(d["peak_linear"],d["peak_violation"],d["peak_common"],
                       d["peak_excess"],c["response"][0][-1])<.001
            rows.append(dict(row=i,stage=t,max_uphill=c["response"][0][-1],
                             exposure=c["response"][0][0],final_norm=c["dual"][0][7],**d))
    write(out,"support",rows)
    write(out,"against_original",deltas)
    paired=[]
    for i in range(2):
        q=read(folder.parent/"matrix_row_dual_v276"/"results"/f"run-{i}.json")
        a=read(out/f"run-{i}.json")
        b=metrics(q)
        assert all(q[k]==a[k] for k in ("model","seed","sequence","order","split"))
        paired.append(dict(row=i,**{k:x-b[k] for k,x in metrics(a).items()}))
    write(out,"against_rows",paired)

if __name__=="__main__":
    report(here)
    readout(here)
    analyze(here)
