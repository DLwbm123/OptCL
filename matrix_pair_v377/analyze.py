"""Reuse the frozen metrics and recompute each paired result from raw counts."""
import json
from pathlib import Path
from statistics import mean
import sys

here = Path(__file__).resolve().parent
out = here/"results"
sys.path.insert(0, str(here.parent))
from matrix_pair_v377.check import validate, verify, models
from matrix_continuous_v361.analyze import score
from matrix_balanced_v375.analyze import get, aggregate, desc, write


def pool(partial=False):
    p = validate()
    runs, cells = get()
    data = {k:dict(r,source=375) for k,r in runs.items() if k[3] in ("identity","adam")}
    assert len(data) == 160
    rows = [dict(c,source=375) for c in cells if c["arm"] in ("identity","adam")]
    for i, job in enumerate(p["jobs"]):
        path = out/f"run-{i}.json"
        if partial and not path.exists():
            continue
        r = verify(i,path)
        m,o,s,a = job
        tag = dict(model=m,order=o,seed=s,arm=a,row=i,source=377)
        vals = []
        for j,c in enumerate(r["stages"]):
            vals.append([100*h/n for h,n in zip(c["hits"],c["total"],strict=True)])
            names = r["sequence"][:j+1] if o >= 0 else r["sequence"]
            for name, h, n in zip(names,c["hits"],c["total"],strict=True):
                rows.append(dict(**tag,step=c["tick"],stage=j+1,domain=name,hits=h,n=n))
        if o >= 0:
            k = r["sequence"].index("photo")
            metrics = dict(**score(vals),photo_first=vals[k][k],photo_final=vals[-1][k],
                           photo_drop=vals[k][k]-vals[-1][k])
            assert abs(metrics["ap"] - metrics["learn"] + .75*metrics["end_loss"]) < 1e-8
        else:
            metrics = dict(ap=mean(vals[-1]),worst=min(vals[-1]),epoch1=mean(vals[0]),
                           epoch5=mean(vals[1]),epoch10=mean(vals[2]))
        metrics["micro"] = 100*sum(c["hits"])/sum(c["total"])
        data[tuple(job)] = dict(**tag,**metrics,tick=r["tick"],elapsed=r["elapsed"],
                                peak_mib=max(t["peak"] for t in r["stages"])/2**20,
                                history_bytes=r["history"][-1]["history_bytes"],profile=r["profile"])
    if not partial:
        assert len(data) == 240 and len(rows) == 2688
        assert sum(v["tick"] for k,v in data.items() if k[3]=="fogo") == 61920
        assert len(list(out.glob("run-*.json"))) == 80
    return p, data, rows


def paired(p, pairs, contrasts):
    seeds, both = [], []
    for g in ("all","mixed"):
        for s in p["seeds"]:
            r = [row for row in pairs if row["control"]=="fogo" and row["group"]==g and row["seed"]==s]
            assert len(r)==2 and set(x["model"] for x in r)==set(models)
            cols = ["ap","micro"] if g=="mixed" else ["ap","old","last","learn","old_learn","end_loss","worst_old","micro"]
            seeds.append(dict(group=g,seed=s,**{k:mean(x[k] for x in r) for k in cols}))
        for k in cols:
            both.append(dict(group=g,metric=k,**desc([x[k] for x in seeds if x["group"]==g])))
    main = next(x for x in both if x["group"]=="all" and x["metric"]=="ap")
    flags = dict(positive=main["delta"]>0, p=main["p"], delta=main["delta"],
                 advantage=main["delta"]>0 and main["p"]<=.05)
    for m in models:
        c = {r["metric"]:r["delta"] for r in contrasts if r["group"]=="all" and
             r["model"]==m and r["control"]=="fogo"}
        flags[m] = dict(ap=c["ap"],old=c["old"],last=c["last"],learn=c["learn"],drop=c["end_loss"])
    return seeds, both, flags


def main():
    p, data, cells = pool()
    summary, contrasts, pairs = aggregate(data,p)
    seeds, both, flags = paired(p,pairs,contrasts)
    for n, rows in [("counts",cells),("runs",list(data.values())),("summary",summary),
                    ("contrasts",contrasts),("paired",pairs),("both_seeds",seeds),("both",both)]:
        write(out/(n+".csv"),rows)
    (out/"decision.json").write_text(json.dumps(flags,indent=2,allow_nan=False)+"\n")
    print(flags)


if __name__=="__main__":
    main()
