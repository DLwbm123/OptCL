"""Check the transfer stream and compare same-order trajectories."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_transfer_v231.analyze import report
from matrix_split_v230.geometry import readout
from matrix_transfer_v231.analyze import metrics
from matrix_stream_v229.analyze import load,write
import math

if __name__=="__main__":
    report(here)
    readout(here)
    out = here/"results"
    details,diffs = [],[]
    for i,params in enumerate(load(here/"plan.json")["parameters"]):
        r = load(out/f"run-{i}.json")
        ref = load(here.parent/"matrix_competition_v257"/"results"/f"run-{i}.json")
        assert all(r[k]==ref[k] for k in ("sequence","split","model","order","seed"))
        assert all(r["stages"][0][k]==ref["stages"][0][k] for k in ("hits","within","groups"))
        a,b = metrics(ref),metrics(r)
        diffs.append(dict(row=i,**{k:a[k]-b[k] for k in a}))
        for t,(s,o) in enumerate(zip(r["stages"],ref["stages"],strict=True),1):
            c = s["checks"]
            assert len(c["response"])==1 and len(c["ages"])==c["blocks"]
            m = dict(zip(c["fields"],c["response"][0],strict=True))
            assert all(math.isfinite(x) for x in m.values())
            assert m["max_uphill"]<.001 and m["max_radius"]<1.001
            assert abs(m["exposure"]-params["increment"]*(t-1))<1.e-6
            for line,(old,inc,total,measured) in zip(c["prior_stats"],c["ages"],strict=True):
                assert inc==params["increment"] and total==old+inc
                assert abs(measured-(line[4]+line[5])/2)<1.e-8
            q = o["checks"]["response"][0]
            details.append(dict(row=i,task=t,**m,adaptive=q[0],adaptive_gain=q[1]))
    write(out,"exposure",details)
    write(out,"adaptive_minus_age",diffs)
