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
    values,diffs = [],[]
    for i,params in enumerate(read(folder/"plan.json")["parameters"]):
        r = read(out/f"run-{i}.json")
        for name in (ref,"matrix_dual_geometry_v260","matrix_dual_v244"):
            old = read(folder.parent/name/"results"/f"run-{i}.json")
            assert all(r[k]==old[k] for k in ("sequence","model","order","seed","split"))
            assert all(a[k]==b[k] for a,b in zip(r["stages"],old["stages"],strict=True)
                       for k in ("steps","frozen","nparam","total","state"))
            x = metrics(old)
            diffs.append(dict(row=i,against=name,**{k:a-x[k] for k,a in metrics(r).items()}))
        for t,s in enumerate(r["stages"],1):
            c = s["checks"]
            assert c["context"]==[1.] and len(c["dual"])==len(c["blend"])==len(c["response"])==1
            assert c["response"][0][-1]<.001 and c["response"][0][-2]<1.001
            d = dict(zip(c["blend_fields"],c["blend"][0],strict=True))
            assert all(math.isfinite(x) for x in d.values())
            assert .99*d["active"]<=d["accepted"]<=d["active"]==540
            assert 0.<=d["zero"]<=540 and 0.<=d["support"]<=540
            assert d["peak_defect"]<=.500001 and d["peak_error"]<=params["accuracy"]+1.e-7
            assert max(d[k] for k in ("peak_gap","peak_objective","peak_uphill"))<.001
            values.append(dict(row=i,stage=t,exposure=c["response"][0][0],
                               ratio=c["dual"][0][-1],**d))
    write(out,"support",values)
    write(out,"against_original",diffs)

if __name__=="__main__":
    report(here)
    readout(here)
    analyze(here)
