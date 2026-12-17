from pathlib import Path
import json
import sys
from statistics import mean,stdev

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"matrix_output_span_v222"))
from evaluation import terminal,load,write


def analyze():
    plan=load(here/"plan.json")
    out=here/"results"
    previous=here.parent/"class_transfer_pair_v221"/"results"
    assert (previous/"decision.json").exists()
    raw,paired,summary=[],[],[]
    for i,job in enumerate(plan["jobs"]):
        a,b=load(previous/f"run-{i}.json"),load(out/f"run-{i}.json")
        assert a["job"]==b["job"]==job and a["rule"]==b["rule"]==plan["rules"][i]
        assert a["info"]==b["info"] and a["recipe"]==b["recipe"]
        assert b["transform"]==plan["transforms"] and "transform" not in a
        for j,k in zip(a["stages"],b["stages"],strict=True):
            assert j["steps"]==k["steps"]==1800 and j["epochs"]==k["epochs"]==50
            assert j["rates"]==k["rates"]
        x,y=terminal(a),terminal(b)
        for label,item in (("paper_transform",x),("source_transform",y)):
            raw.append(dict(condition=label,method=b["rule"],seed=job[3],**item))
        paired.append(dict(condition="source_minus_paper_transform",method=b["rule"],seed=job[3],
                           **{k:y[k]-x[k] for k in x}))
    for label in dict.fromkeys(r["condition"] for r in raw+paired):
        for method in ("reference","rms"):
            rows=[r for r in raw+paired if r["condition"]==label and r["method"]==method]
            assert len(rows)==2 and len({r["seed"] for r in rows})==2
            summary.append(dict(condition=label,method=method,n=2,
                                **{k:mean(r[k] for r in rows) for k in x},AP_sd=stdev(r["AP"] for r in rows)))
    for name,data in (("runs",raw),("pairs",paired),("summary",summary)):
        write(out,name,data)
    decision=dict(selection=None,development_only=True,paper_compatible=False,
                  positive_ap_both_seeds={m:all(r["AP"]>0 for r in paired if r["method"]==m)
                                         for m in ("reference","rms")})
    (out/"decision.json").write_text(json.dumps(decision,indent=2)+"\n")
    for r in summary:
        print(r["condition"],r["method"],*[round(r[k],3) for k in ("AP","old","learn","last","avg_peak","pred_last")])
    print(decision)


if __name__=="__main__":
    analyze()
