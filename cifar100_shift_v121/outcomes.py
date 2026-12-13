"""Post-hoc, paired outcomes. No new predictions. These counters are not a promotion rule."""
from collections import Counter
from pathlib import Path
import csv
from statistics import mean

folder=Path(__file__).resolve().parent/"results"
with (folder/"probes.csv").open() as f:
    data=list(csv.DictReader(f))
rows=[]
for arm in sorted({x["arm"] for x in data}):
    items=[r for r in data if r["arm"]==arm]
    orders=sorted({r["order"] for r in items})
    for order in orders+["all"]:
        group=[r for r in items if order=="all" or order==r["order"]]
        assert len(group)==(9*len(orders) if order=="all" else 9)
        signs=Counter()
        for r in group:
            loss,accuracy=float(r["actual_old"]),float(r["within_old"])
            if not int(r["chosen"]):
                assert loss==accuracy==0.
                continue
            a="lower" if loss<0 else "higher" if loss>0 else "same"
            b="won" if accuracy>0 else "lost" if accuracy<0 else "tied"
            signs[a+"_"+b]+=1
        entry=dict(arm=arm,order=order,total=len(group),accepted=sum(signs.values()))
        for change in ("lower","same","higher"):
            for result in ("won","tied","lost"):
                key=change+"_"+result
                entry[key]=signs[key]
        for k in ("actual_old","actual_current","within_old","within_new"):
            entry[k]=mean(float(r[k]) for r in group)
        entry["both_losses_lower"]=sum(float(r["actual_old"])<0 and float(r["actual_current"])<0
                                       for r in group)
        rows.append(entry)
with (folder/"outcomes.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
