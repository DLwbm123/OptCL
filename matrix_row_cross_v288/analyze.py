"""Check the transfer stream and compare same-order trajectories."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_transfer_v231.analyze import report
from matrix_split_v230.geometry import readout
from matrix_transfer_v231.analyze import read,metrics,write
from statistics import mean
import math


def paired(folder):
    out=folder/"results"
    plan=read(folder/"plan.json")
    refs=[read(folder.parent/d/"plan.json")["parameters"][0]
          for d in ("matrix_transfer_context_v265","matrix_row_dual_v276")]
    pairs,records,summary=[],[],[]
    for m,kind in enumerate(plan["models"]):
        for j,(order,seed) in enumerate(plan["pairs"]):
            if j<2:
                dirs=[("matrix_competition_v257","matrix_row_dual_v276"),
                      ("matrix_transfer_context_v265","matrix_row_transfer_v279")][j]
                streams=[read(folder.parent/d/"results"/f"run-{m}.json") for d in dirs]
            else:
                streams=[read(out/f"run-{(j-2)*4+2*m+k}.json") for k in range(2)]
            base,row=streams
            tag=dict(model=kind,order=order,seed=seed,additional=int(j>=2))
            for k,r in enumerate(streams):
                assert (r["order"],r["seed"],r["model"])==(order,seed,kind)
                opt=r["parameters"].copy()
                if j>=2:
                    assert opt.pop("bounded")==bool(k)
                if j==k==0:
                    assert "condition" not in opt
                    opt["condition"]=True
                assert opt==refs[k]
                assert r["sequence"]==row["sequence"] and r["split"]=="development"
                assert all(a[key]==b[key] for a,b in zip(r["stages"],base["stages"],strict=True)
                           for key in ("nparam","state","total","steps","frozen"))
                for t,s in enumerate(r["stages"],1):
                    c=s["checks"]
                    if j or k:
                        assert c["context"]==[1.]
                    assert len(c["response"])==1 and c["response"][0][-1]<.001
                    if k:
                        d=dict(zip(c["row_fields"],c["row_stats"][0],strict=True))
                        assert all(math.isfinite(y) for y in d.values())
                        assert d["count"]==540 and 0.<=d["accepted"]<=540
                        assert d["peak_bound"]<=refs[k]["row_tolerance"]+1.e-7
                        assert max(d["peak_violation"],d["peak_common"])<.001
                        records.append(dict(**tag,stage=t,**d))
            a,b=metrics(row),metrics(base)
            gain={key:a[key]-b[key] for key in a}
            acc=sum(s["checks"]["row_stats"][0][1] for s in row["stages"])/5400
            passed=int(gain["ap"]>=.5-1.e-9 and gain["old"]>0 and gain["learn"]>=-2.5-1.e-9
                       and gain["last"]>=-2.5-1.e-9 and gain["within_old"]>=-1.-1.e-9
                       and gain["gap_old"]<0 and acc>=.99)
            pairs.append(dict(**tag,ap_before=b["ap"],ap_after=a["ap"],**gain,accept=acc,passed=passed))
        sample=[d for d in pairs if d["model"]==kind]
        for field,values in [("all",[0]),("additional",[0,1]),("order",[6561,6562]),
                             ("seed",[495101,495102])]:
            for value in values:
                part=[d for d in sample if field=="all" or d[field]==value]
                assert len(part)==(4 if field=="all" else 2)
                summary.append(dict(model=kind,group=field,value=value,n=len(part),
                                    passes=sum(r["passed"] for r in part),
                                    **{k:mean(r[k] for r in part) for k in ("ap_before","ap_after",*gain)}))
    write(out,"crossed",pairs)
    write(out,"summary",summary)
    write(out,"bounds",records)

if __name__=="__main__":
    report(here)
    readout(here)
    paired(here)
