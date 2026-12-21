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
    records = []
    for i,job in enumerate(load(here/"plan.json")["jobs"]):
        r = load(here/"results"/f"run-{i}.json")
        for s in r["stages"]:
            c = s["checks"]
            for line in c.get("anchor",[]):
                z = dict(zip(c["anchor_columns"],line,strict=True))
                assert c["prior_stats"][int(z["index"])][3]>.5
                assert abs(z["projected"]**2-z["common"]**2-z["entry_direction"]**2)<1.e-5
                records.append(dict(row=i,task=s["stage"],**z))
    if records:
        write(here/"results","anchor",records)
    from matrix_transfer_v231.analyze import metrics
    panel = []
    for i in range(2):
        group = [load(next(here.parent.glob(f"matrix_*_v{v}"))/"results"/f"run-{i}.json")
                 for v in (236,240,246,247)]
        base = group[0]
        for run in group:
            assert all(run[k]==base[k] for k in ("model","seed","order","sequence","split"))
            assert all(a[k]==b[k] for a,b in zip(base["stages"],run["stages"],strict=True)
                       for k in ("total","nparam","frozen","steps"))
            eligible = [x["checks"].get("anchor",[]) for x in run["stages"]]
            if run["phase"] in (240,247):
                assert all(len(z)==1 and int(z[0][0])==(20,51)[i] for z in eligible)
        a,b,c,d = map(metrics,group)
        for k in a:
            panel.append(dict(row=i,model=base["model"],metric=k,v236=a[k],v240=b[k],v246=c[k],v247=d[k],
                              add_anchor=d[k]-c[k],add_budget=d[k]-b[k],interaction=d[k]-b[k]-c[k]+a[k]))
    write(here/"results","interaction",panel)
