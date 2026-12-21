"""Check the transfer stream and compare same-order trajectories."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_transfer_v231.analyze import report
from matrix_split_v230.geometry import readout
from matrix_transfer_v231.analyze import metrics,read,write
import math

if __name__=="__main__":
    report(here)
    readout(here)
    out = here/"results"
    details,diffs = [],[]
    for i,params in enumerate(read(here/"plan.json")["parameters"]):
        cur = read(out/f"run-{i}.json")
        ref = read(here.parent/"matrix_competition_v257"/"results"/f"run-{i}.json")
        assert all(cur[k]==ref[k] for k in ("sequence","seed","model","order","split"))
        assert all(cur["stages"][0][k]==ref["stages"][0][k] for k in ("hits","within","groups"))
        old = metrics(ref)
        diffs.append(dict(row=i,**{k:x-old[k] for k,x in metrics(cur).items()}))
        delta = 0.
        for t,(s,r) in enumerate(zip(cur["stages"],ref["stages"],strict=True),1):
            assert all(s[k]==r[k] for k in ("steps","frozen","nparam","total"))
            c = s["checks"]
            assert c["context"]==[1.] and c["group_shapes"]==1
            assert len(c["response"])==len(c["shared"])==len(c["dual"])==1
            assert c["response"][0][-1]<.001 and c["response"][0][-2]<1.001
            m,n,mass,rank,tail,trace = c["shared"][0]
            assert 0.<mass<=1.00001 and rank<=params["capacity"] and 0.<trace<=t+1.e-4
            assert c["group_bytes"]==8*n*rank and delta<=tail
            assert s["state"]==r["state"] and len(c["rotation"])==int(t>1)
            event = dict.fromkeys(c["rotation_fields"],0.)
            if t>1:
                event = dict(zip(c["rotation_fields"],c["rotation"][0],strict=True))
                assert all(math.isfinite(v) for v in event.values()) and event["delta"]==delta
                assert event["bound"]<=params["tolerance"]+1.e-7
                assert abs(event["bound"]-delta*event["strength"])<1.e-7
                assert event["accepted"]>=.99*event["active"]>0.
                assert max(event[k] for k in ("max_gap","max_increase"))<.001
                assert event["max_residual_bound"]<=1.e-6
            details.append(dict(row=i,task=t,mass=mass,rank=rank,tail=tail,trace=trace,
                                extra=c["group_bytes"],combined=s["state"]+c["group_bytes"],**event))
            delta = tail
    write(out,"transport",details)
    write(out,"against_original",diffs)
