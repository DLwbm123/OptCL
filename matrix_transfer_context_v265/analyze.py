"""Check the transfer stream and compare same-order trajectories."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_transfer_v231.analyze import report
from matrix_split_v230.geometry import readout
from matrix_transfer_v231.analyze import metrics
from matrix_stream_v229.analyze import load,write
from statistics import mean,median_low
import math

if __name__=="__main__":
    report(here)
    readout(here)
    out = here/"results"
    paired,summary,records = [],[],[]
    for i,params in enumerate(load(here/"plan.json")["parameters"]):
        for j,folders in enumerate((("matrix_competition_v257","matrix_dual_v244"),
                                    (here.name,"matrix_context_v262"))):
            samples = [load(here.parent/f/"results"/f"run-{i}.json") for f in folders]
            ref = here.parent/"matrix_direction_attribution_v217"/"results"
            samples.extend(load(ref/f"run-{idx}.json") for idx in (2*j+i,16+2*j+i))
            r = samples[0]
            assert all(r[k]==samples[1][k] for k in ("sequence","model","seed","order","split"))
            assert all(r["stages"][0][k]==samples[1]["stages"][0][k] for k in ("hits","within","groups"))
            for t,s in enumerate(r["stages"],1):
                c = s["checks"]
                expected = min(1.,params["prior"]*median_low(x[2] for x in c["prior_stats"]))
                # A historical result can be pooled only if the added group test is the identity.
                assert abs(expected-c.get("context",[1.])[0])<1.e-6
                assert expected==1. and len(c["response"])==1
                untreated = samples[1]["stages"][t-1]["checks"]
                other = min(1.,params["prior"]*median_low(x[2] for x in untreated["prior_stats"]))
                assert other==1. and untreated.get("context",[1.])==[1.]
                assert len(untreated["dual"])==len(c["dual"])==1
                a = dict(zip(c["fields"],c["response"][0],strict=True))
                assert all(math.isfinite(v) for v in a.values())
                assert a["max_radius"]<1.001 and a["max_uphill"]<.001
                w = [1.-line[3] for line in c["prior_stats"]]
                h = sum(v*d[0] for v,d in zip(w,c["masses"],strict=True))/sum(w)
                assert abs(h-a["exposure"])<1.e-6
                records.append(dict(model=r["model"],order=r["order"],seed=r["seed"],
                                    stage=t,context=expected,**a))
            for name,sample in zip(("adjusted","base","restore","FOGO"),samples,strict=True):
                assert all(r[k]==sample[k] for k in ("model","seed","order","sequence","split"))
                paired.append(dict(model=r["model"],order=r["order"],seed=r["seed"],
                                   variant=name,**metrics(sample)))
        for name in ("adjusted","base","restore","FOGO"):
            group = [x for x in paired if x["model"]==r["model"] and x["variant"]==name]
            assert len(group)==2
            summary.append(dict(model=r["model"],variant=name,
                                **{k:mean(x[k] for x in group) for k in metrics(r)}))
    write(out,"exposure",records)
    write(out,"all_pairs",paired)
    write(out,"two_orders",summary)
