"""Descriptive check of the original hypothesis on the 12 distinct order/seed pairs."""
from pathlib import Path
from statistics import mean
import csv
from analyze import save

root=Path(__file__).resolve().parent
columns=("old","new","avg","new_cross","new_cross_won","new_cross_lost","check_cross",
         "new_within","old_cross","new_won","new_lost")
models=("cnn","transformer","language")


def compare():
    orders=set()
    effects=[]
    for study,folder in (("original",root.parent/"transfer_exchange_v158"),("repeat",root)):
        with (folder/"results"/"paired.csv").open() as f:
            rows=list(csv.DictReader(f))
        idx={(r["i"],r["arm"]):r for r in rows}
        found={(r["order"],r["seed"]) for r in rows}
        assert len(found)==6 and not found.intersection(orders)
        orders.update(found)
        for i in range(1,19):
            m=idx[str(i),"exchange"]
            for arm in ("base","pool","free","local"):
                r=idx[str(i),arm]
                effects.append(dict(study=study,against=arm,kind=m["kind"],order=m["order"],
                            seed=m["seed"],**{k:float(m[k])-float(r[k]) for k in columns}))
    assert len({o for o,s in orders})==len({s for o,s in orders})==12
    results=[]
    for study in ("original","repeat","both"):
        for model in ("all",*models):
            for arm in ("base","pool","free","local"):
                q=[r for r in effects if r["against"]==arm and (study=="both" or r["study"]==study)
                    and (model=="all" or r["kind"]==model)]
                ids=sorted(set(r["order"] for r in q))
                stats=dict(study=study,kind=model,against=arm,n=len(q),orders=len(ids))
                for col in columns:
                    vals=[mean(r[col] for r in q if r["order"]==j) for j in ids]
                    leave=[mean(vals[:j]+vals[j+1:]) for j in range(len(ids))]
                    stats[col]=mean(vals)
                    stats[col+"_orders_up"]=sum(v>1.e-8 for v in vals)
                    stats[col+"_orders_down"]=sum(v< -1.e-8 for v in vals)
                    stats[col+"_loo_low"]=min(leave)
                    stats[col+"_loo_high"]=max(leave)
                results.append(stats)
    save("replication",results)


if __name__=="__main__":
    compare()
