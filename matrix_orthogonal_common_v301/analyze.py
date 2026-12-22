"""Check the transfer stream and compare same-order trajectories."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_transfer_v231.analyze import report,metrics,read,write
from matrix_split_v230.geometry import readout
import math


def analyze(folder,ref="matrix_row_dual_v276"):
    out = folder/"results"
    rows,deltas=[],[]
    for i,params in enumerate(read(folder/"plan.json")["parameters"]):
        r=read(out/f"run-{i}.json")
        old=read(folder.parent/ref/"results"/f"run-{i}.json")
        assert all(r[k]==old[k] for k in ("model","order","seed","sequence","split"))
        assert all(s[k]==a[k] for s,a in zip(r["stages"],old["stages"],strict=True)
                   for k in ("total","nparam","steps","frozen"))
        assert all(r["stages"][0][k]==old["stages"][0][k] for k in ("hits","within","groups"))
        refvals=metrics(old)
        deltas.append(dict(row=i,**{k:x-refvals[k] for k,x in metrics(r).items()}))
        for t,s in enumerate(r["stages"],1):
            c=s["checks"]
            assert c["context"]==[1.] and len(c["row_stats"])==len(c["dual"])==1
            r0=dict(zip(c["row_fields"],c["row_stats"][0],strict=True))
            assert r0["count"]==s["steps"]==540 and 0<=r0["accepted"]<=540
            assert r0["peak_bound"]<=params["row_tolerance"]+1.e-7
            assert max(r0["peak_violation"],r0["peak_common"],c["response"][0][-1])<.001
            assert c["group_shapes"]<=1 and len(c["shared"])==len(c["gauge"])<=1
            assert c["history_bytes"]==old["stages"][t-1]["checks"]["history_bytes"]+c["group_bytes"]
            if not c["gauge"]:
                rows.append(dict(row=i,stage=t,paired=0,row_accepted=r0["accepted"]))
                continue
            d=dict(zip(c["gauge_fields"],c["gauge"][0],strict=True))
            assert all(math.isfinite(x) for x in d.values())
            assert 0<=d["changed"]<=d["accepted"]<=d["count"]<=540
            assert min(d["confidence_left"],d["confidence_right"],d["pair_gate"])>=0.
            assert max(d["confidence_left"],d["confidence_right"],d["pair_gate"])<=540.001
            e=dict(zip(c["shared_fields"],c["shared"][0],strict=True))
            assert all(math.isfinite(x) for x in e.values())
            assert c["group_bytes"]==8*e["n"]*c["group_shapes"]
            assert d["count"]==e["past"]==(540 if e["prior"] else 0)
            assert max(e["peak_past"],e["peak_project"])<.001
            assert max(d[k] for k in d if k.startswith("peak_"))<.001
            rows.append(dict(row=i,stage=t,paired=1,row_accepted=r0["accepted"],
                             row_bound=r0["peak_bound"],extra_bytes=c["group_bytes"],**d,**e))
    write(out,"residual",rows)
    write(out,"against_original",deltas)
    comparisons=[]
    for i in range(2):
        r=read(out/f"run-{i}.json")
        for v in ("matrix_competition_v257","matrix_joint_direction_v299"):
            q=read(folder.parent/v/"results"/f"run-{i}.json")
            assert all(q[k]==r[k] for k in ("order","seed","sequence","model","split"))
            ref=metrics(q)
            comparisons.append(dict(row=i,against=v.split("_")[-1],
                                    **{k:x-ref[k] for k,x in metrics(r).items()}))
    write(out,"comparisons",comparisons)

if __name__=="__main__":
    report(here)
    readout(here)
    analyze(here)
