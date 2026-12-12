"""Post-hoc summaries of observed probes. A transition is not an independent run."""
from statistics import mean, median
from pathlib import Path
import csv
import json

here=Path(__file__).resolve().parent
base=here/"results"
cfg=json.loads((here/"lock.json").read_text())
assert len(cfg["pairs"])==3 and not cfg["confirm"]


def load(s,kind):
    with (base/(s+"_"+kind+".csv")).open() as f:
        return list(csv.DictReader(f))


def summary(s,a):
    p=[x for x in load(s,"probes") if x["arm"]==a]
    assert len(p)==27
    t=[v for v in load(s,"trace") if v["arm"]==a and v["when"]=="final"]
    w=[x for x in load(s,"checks") if x["arm"]==a]
    assert len(t)==3
    info=dict(setting=s,arm=a)
    for k in ("seen","within","cross"):
        info["first_"+k]=mean(float(x["early_"+k]) for x in p)
        info["end_"+k]=mean(float(x["later_"+k]) for x in p)
        info["change_"+k]=info["end_"+k]-info["first_"+k]
    info["competition"]=info["change_within"]-info["change_seen"]
    info["at_first_new"]=mean(float(x["new_first"]) for x in p)
    info["decreased"]=sum(float(x["early_seen"])>float(x["later_seen"]) for x in p)
    for k in ("loss","local","competition"):
        info["final_"+k]=mean(float(x[k]) for x in t)
    assert abs(info["final_loss"]-info["final_local"]-info["final_competition"])<1.e-7
    high=[x for x in w if float(x["leakage"])>.001]
    info.update(audits=len(w),above=len(high),stages=" ".join(map(str,sorted(set(int(x["stage"]) for x in high)))),
                epochs=" ".join(map(str,sorted(set(int(x["epoch"]) for x in high)))),
                median_residual=median(float(x["leakage"]) for x in w) if w else None)
    return info


if __name__=="__main__":
    rows=[summary(s,a) for s in ("vision","language")
          for a in cfg["arms"]+(cfg["rank_control"] if s=="language" else [])]
    with (base/"transition.csv").open("w",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    for r in rows:
        if r["arm"]=="coupled":
            print(r)
