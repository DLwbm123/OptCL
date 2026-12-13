"""All paired streams with the exact original exchange rule. Order is the aggregation unit."""
from pathlib import Path
import csv
from statistics import mean
from analyze import root,save

cohorts=[("v158",root.parent/"transfer_exchange_v158"),("v158b",root.parent/"transfer_recovery_v158b"),
         ("v158c",root)]
against=("base","pool","local","free")
metrics=("old","new","avg","new_cross","new_cross_won","new_cross_lost","check_cross","new_within","old_cross")


def run():
    rows=[]
    checks=[]
    for version,path in cohorts:
        with (path/"results/paired.csv").open() as f:
            lookup={(r["i"],r["arm"]):r for r in csv.DictReader(f)}
        with (path/"results/solver.csv").open() as f:
            audit={r["i"]:r for r in csv.DictReader(f) if r["arm"]=="exchange"}
        for i in map(str,range(1,19)):
            m=lookup[i,"exchange"]
            s=audit[i]
            assert float(s["teacher"])>=float(s["reference"])>0.
            checks.append(dict(version=version,order=m["order"],seed=m["seed"],kind=m["kind"],
                  retained=float(s["teacher"])/float(s["reference"]),changed=int(s.get("changed_pool",s.get("changed"))),
                  released=float(s["released"]),restored=float(s["restored"]),gap=float(s["gap"]),
                  delta_old=m["delta_old"],delta_new=m["delta_new"],delta_avg=m["delta_avg"]))
            for arm in against:
                b=lookup[i,arm]
                assert all(b[k]==m[k] for k in ("order","seed","kind"))
                rows.append(dict(version=version,order=m["order"],seed=m["seed"],kind=m["kind"],
                    reference=arm,**{k:float(m[k])-float(b[k]) for k in metrics}))
    assert len({r["order"] for r in rows})==len({r["seed"] for r in rows})==18
    tables=[]
    per_order=[]
    for version in ("all",*(k for k,_ in cohorts)):
        for model in ("all","cnn","transformer","language"):
            for ref in against:
                take=[r for r in rows if r["reference"]==ref and (version=="all" or r["version"]==version)
                      and (model=="all" or r["kind"]==model)]
                orders=sorted({r["order"] for r in take})
                assert len(orders)==(18 if version=="all" else 6)
                assert len(take)==(3 if model=="all" else 1)*len(orders)
                per=[dict(order=o,reference=ref,**{k:mean(r[k] for r in take if r["order"]==o)
                       for k in metrics}) for o in orders]
                if version==model=="all":
                    per_order.extend(per)
                summary=dict(version=version,kind=model,reference=ref,n=len(take),orders=len(orders))
                for k in metrics:
                    vals=[v[k] for v in per]
                    sensitivity=[mean(vals[:j]+vals[j+1:]) for j in range(len(vals))]
                    summary[k]=mean(vals)
                    summary[k+"_up"]=sum(v>1.e-8 for v in vals)
                    summary[k+"_down"]=sum(v< -1.e-8 for v in vals)
                    summary[k+"_loo_min"]=min(sensitivity)
                    summary[k+"_loo_max"]=max(sensitivity)
                tables.append(summary)
    save("replication",tables)
    save("by_order",per_order)
    save("teacher",checks)


if __name__=="__main__":
    run()
