"""Decompose the factorial effects and the historical gap without changing the decision."""
from statistics import mean
from analyze import out,save
import csv


def run():
    assert (out/"decision.json").is_file()
    raw=list(csv.DictReader((out/"runs.csv").open()))
    audit=list(csv.DictReader((out/"checks.csv").open()))
    curves,diffs=[],[]
    for model in ("cnn","transformer"):
        for r in raw:
            if r["model"]!=model or r["role"]!="restore":
                continue
            a,=[b for b in raw if b["model"]==model and b["role"]=="previous" and b["seed"]==r["seed"]]
            assert a["order"]==r["order"]
            z={k:float(r[k])-float(a[k]) for k in ("ap","af","old","learn","last","first","within_old","gap_old")}
            assert abs(z["ap"]-.9*z["old"]-.1*z["last"])<1.e-6
            diffs.append(dict(model=model,seed=r["seed"],order=r["order"],**z))
        for k in ("average","restore","average_restore"):
            for t in range(2,11):
                hits=[r for r in audit if r["model"]==model and r["role"]==k and int(r["stage"])==t]
                assert len(hits)==2
                vals={f:mean(float(r[f]) for r in hits) for f in
                      ("work","projected","gain","actual","ratio","shared_norm","fresh_norm","shared_actual","fresh_actual")}
                curves.append(dict(model=model,role=k,stage=t,**vals))
    save(out,"budget-by-stage",curves)
    save(out,"exploratory-v168",diffs)


if __name__=="__main__":
    run()
