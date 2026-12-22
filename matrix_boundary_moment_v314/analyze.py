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
            c=s["checks"]
            old_stage=old["stages"][t-1]
            assert c["context"]==[1.] and len(c["row_stats"])==len(c["dual"])==1
            q=dict(zip(c["row_fields"],c["row_stats"][0],strict=True))
            assert q["count"]==s["steps"]==540 and 0<=q["accepted"]<=540
            assert q["peak_bound"]<=params["row_tolerance"]+1.e-7
            assert max(q["peak_violation"],q["peak_common"],c["response"][0][-1])<.001
            assert c["history_bytes"]==old_stage["checks"]["history_bytes"]+c["group_bytes"]
            assert s["state"]==old_stage["state"]
            assert c["group_shapes"]<=1 and len(c["boundary"])<=1
            # These comparisons concern the actual training path and readout counts.
            same=int(all(c[k]==old_stage["checks"][k] for k in ("totals","row_stats","dual")))
            diff=sum(abs(x-y) for x,y in zip(s["within"],old_stage["within"],strict=True))
            d=dict.fromkeys(c["boundary_fields"],0.)
            if c["boundary"]:
                d=dict(zip(c["boundary_fields"],c["boundary"][0],strict=True))
                assert all(math.isfinite(x) for x in d.values())
                assert c["group_bytes"]==16*d["n"]*c["group_shapes"]
                assert 0<=d["accepted"]<=d["tried"]<=d["history"]<=1
                assert d["count_a"]+d["count_b"]<=s["steps"]
                if d["accepted"]:
                    assert d["lo"]>d["spread"] and min(d["current_support"],d["past_support"])>0.
                    assert d["bound"]+d["rounding"]<=params["boundary_tolerance"]
                    assert d["center"]<=params["boundary_tolerance"]
                else:
                    assert d["moved"]==0.
            rows.append(dict(row=i,stage=t,**d,extra_bytes=c["group_bytes"],row_accepted=q["accepted"],
                             row_bound=q["peak_bound"],same_training=same,within_difference=diff))
    write(out,"boundary",rows)
    write(out,"against_original",deltas)


if __name__=="__main__":
    report(here)
    readout(here)
    analyze(here)
