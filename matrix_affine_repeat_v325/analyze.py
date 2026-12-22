"""Audit complete trajectories before reporting."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_stream_v229.analyze import report,write,load
from matrix_trajectory_v228.fixed_groups import summary,transitions
from matrix_split_v230.geometry import readout
import math


from matrix_stream_v229.analyze import prior
from statistics import mean


def run(v,i=0):
    p,=here.parent.glob("*_v%d/results/run-%d.json"%(v,i))
    return load(p)


def controls(j):
    return {"split":run(243,1) if j else run(230),
            "turn":run(294 if j else 274),"orthogonal":run(307 if j else 296),
            "matched":run(243,2*j),"FOGO":prior("ten",j,"reference")}


def audit_run(r,ref):
    assert r["job"]==ref["job"] and r["recipe"]==ref["recipe"]
    assert r["stages"][0]["grid"]==ref["stages"][0]["grid"]
    rows=[]
    for t,(a,b) in enumerate(zip(r["stages"],ref["stages"],strict=True),1):
        assert all(a[k]==b[k] for k in ("draws","stored_groups","lr","rates","steps","epochs"))
        c=a["checks"]
        assert c["context"]==[0.] and not c.get("dual")
        assert a["optimizer_history"]==b["optimizer_history"]+c["chart_bytes"]
        if t==1:
            previous=set()
            fitted=[]
        rows_by_id={v[0]:dict(zip(c["chart_fields"],v,strict=True)) for v in c["chart"]}
        assert set(rows_by_id)==previous
        for raw in c["fit"]:
            d=dict(zip(c["fit_fields"],raw,strict=True))
            assert all(math.isfinite(x) for x in raw)
            idx=d["index"]
            assert d["steps"]==a["steps"] and d["used"]==int(idx in previous)
            if d["trusted"]:
                assert d["bsq"]>0 and d["energy"]>0 and 0<=d["held"]<d["energy"]
                assert d["common"]<=.002*d["energy"] and d["bsum"]<=.002*d["bsq"]
                assert d["error"]<=1.e-6
                previous.add(idx)
            fitted.append(dict(task=t,**d))
        assert c["chart_bytes"]==4*sum(c["prior_stats"][idx][1] for idx in previous)
        for d in rows_by_id.values():
            assert all(math.isfinite(v) for v in d.values())
            assert 0<=d["active"]<=d["accept"]<=d["count"]==a["steps"]
            assert d["peak_error"]<=r["parameters"]["chart_tol"]+1.e-7
            assert max(d["peak_uphill"],d["peak_radius"],d["peak_charge"])<=.001
            rows.append(dict(task=t,**d))
    attempted=sum(r["count"] for r in rows)
    accepted=sum(r["accept"] for r in rows)
    return fitted,rows,dict(steps=attempted,accepted=accepted,fits=sum(x["trusted"] for x in fitted),
                            numerical_pass=int(attempted>0 and accepted>=.99*attempted))


def internal(x):
    return int(x["AP"]>=.5-1.e-8 and x["old"]>0. and x["cross"]<0.
               and min(x[k] for k in ("within","learn","last"))>=-1.-1.e-8)


def paired():
    scores,checks,delta=[],[],[]
    out=here/"results"
    for j in (0,1):
        ref=controls(j)
        r=run(325 if j else 306)
        assert r["parameters"]==run(306)["parameters"] and r["rule"]=="chart"
        seed=73621+j
        fitted,rows,num=audit_run(r,ref["split"])
        checks.append(dict(seed=seed,**num))
        if j:
            write(out,"fitted",fitted)
            write(out,"chart",rows)
        now=summary(r,transitions(r))
        scores.append(dict(rule="chart",seed=seed,**now))
        for label,z in ref.items():
            assert r["job"][3]==z["job"][3]==seed
            old=summary(z,transitions(z))
            scores.append(dict(rule=label,seed=seed,**old))
            x={k:now[k]-v for k,v in old.items()}
            flag=(internal(x) if label=="split" else
                  int(min(x["last"],x["learn"])>=-2.5-1.e-8) if label=="FOGO" else "")
            delta.append(dict(seed=seed,against=label,criterion=flag,**x))
    means=[]
    for rule in ["chart",*ref]:
        data=[x for x in scores if x["rule"]==rule]
        assert len(data)==2
        means.append(dict(rule=rule,**{k:mean(x[k] for x in data) for k in now}))
    for name,d in (("activity",checks),("both",scores),("paired",delta),("means",means)):
        write(out,name,d)


if __name__=="__main__":
    report(here)
    readout(here)
    paired()
