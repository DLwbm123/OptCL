"""Audit complete trajectories before reporting."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_stream_v229.analyze import report,write,load
from matrix_trajectory_v228.fixed_groups import summary,transitions
from matrix_split_v230.geometry import readout
import math


def record(c,t,i):
    r=c["mixture"]
    assert all(math.isfinite(x) for x in r.values())
    if t==1:
        assert r=={"blocks":0}
        return dict(row=i,stage=t,**r)
    assert r["blocks"]>0 and r["moments_bytes"]>0 and 0.<=r["dual"]<=1.
    x,y=r["recent"],r["full"]
    scale=max(1.e-60,r["cost_base"]+r["cost_recent"]+r["cost_full"])
    value=min(r[f"{k}_recent"]*x+r[f"{k}_full"]*y for k in ("first","second"))-.5*(x*x+y*y)
    assert abs(value-r["score"])<1.e-9
    rhs=((1.-x-y)*r["cost_base"]+x*r["cost_recent"]+y*r["cost_full"])
    assert max(0.,-x,-y,x+y-1.,(rhs-r["cost_base"])/scale)<=r["violation"]+1.e-10
    passed=(r["accepted"]==1 and min(x,y)>=-1.e-10 and x+y<=1.+1.e-10 and r["score"]>=-1.e-10
            and r["violation"]<=1.e-10 and max(r["bound"],r["excess"])<=.0005)
    if passed:
        assert r["cost_candidate"]<=r["cost_base"]+.0005*scale
    return dict(row=i,stage=t,**r,passed=int(passed),active=int(passed and r["ratio"]>0.),
                reduction=(r["cost_base"]-r["cost_candidate"])/max(r["cost_base"],1.e-60))


def audit_run(r,ref):
    assert r["job"]==ref["job"] and r["recipe"]==ref["recipe"]
    assert r["stages"][0]["grid"]==ref["stages"][0]["grid"]
    rows=[]
    for t,(a,b) in enumerate(zip(r["stages"],ref["stages"],strict=True),1):
        assert all(a[k]==b[k] for k in ("draws","stored_groups","lr","rates","steps","epochs"))
        c=a["checks"]
        assert a["optimizer_history"]==b["optimizer_history"]
        assert c["context"]==[0.] and not c.get("row_stats") and not c.get("dual")
        assert c["before_readout"] and c["endpoint_clock"]==1420
        assert all(z[3]==1. for z in c["prior_stats"])
        rows.append(record(c,t,0))
    return rows


if __name__=="__main__":
    scores=report(here)
    readout(here)
    dst=here/"results"
    ref=load(here.parent/"matrix_split_v230"/"results"/"run-0.json")
    r=load(dst/"run-0.json")
    rows=audit_run(r,ref)
    write(dst,"mixture",rows)
    vals=summary(ref,transitions(ref))
    write(dst,"against_split",[{k:scores[0][k]-v for k,v in vals.items()}])
