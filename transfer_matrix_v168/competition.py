"""Post-hoc accounting of entry accuracy and the earliest groups, without fitting a readout."""
from pathlib import Path
from statistics import mean
import json
from analyze import out,table,load,scores
from diagnose import reduce


def accounting(n):
    records=load(n)
    rows=[]
    for (m,p,a),r in records.items():
        stages=r["stages"]
        metrics=scores(stages)
        subsets=[("entry",[(i,i) for i in range(10)],"plastic"),
                 ("last",[(9,9)],"last"),
                 ("first5",[(9,i) for i in range(5)],"early"),
                 ("old9",[(9,i) for i in range(9)],"old")]
        for tag,indices,key in subsets:
            def avg(k):
                return mean(stages[t][k][i]/5 for t,i in indices)
            local,joint=avg("within"),avg("seen")
            assert abs(joint-metrics[key])<1e-8
            rows.append(dict(model=r["model"],arm=a,pair=p,order=r["order"],seed=r["seed"],
                        subset=tag,local=local,lost=local-joint,joint=joint))
    table(out/f"competition-{n}.csv",rows)
    table(out/f"competition-means-{n}.csv",list(reduce(rows,["model","arm","subset"],["local","lost","joint"])))
    primary=json.loads(Path(f"phase{n}.json").read_text())["primary"]
    paired=[]
    for x in rows:
        if x["arm"]==primary:
            continue
        y,=[z for z in rows if z["model"]==x["model"] and z["arm"]==primary and
            (z["pair"],z["subset"])==(x["pair"],x["subset"])]
        delta={k:y[k]-x[k] for k in ("local","lost","joint")}
        assert abs(delta["joint"]-delta["local"]+delta["lost"])<1e-8
        paired.append(dict(model=y["model"],arm=primary,ref=x["arm"],subset=x["subset"],
                           order=y["order"],seed=y["seed"],**delta))
    table(out/f"competition-pairs-{n}.csv",paired)
    table(out/f"competition-effects-{n}.csv",list(reduce(paired,["model","arm","ref","subset"],
                                                            ["local","lost","joint"])))


if __name__=="__main__":
    for p in sorted(Path(".").glob("phase[0-9]*.json")):
        cfg=json.loads(p.read_text())
        if cfg.get("confirmation"):
            accounting(cfg["id"])
