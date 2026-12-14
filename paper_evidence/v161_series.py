"""Recompute the version summary and one-order omission checks from paired aggregates."""
import csv
import json
from pathlib import Path
from statistics import mean

out=Path(__file__).resolve().parent
root=out.parent


def read(folder,stem):
    with (folder/"results"/(stem+".csv")).open() as f:
        return list(csv.DictReader(f))


def save(filename,rows):
    with (out/filename).open("w",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run():
    studies=[("transfer_reserve_v161","exploration","reserve"),
             ("transfer_path_v161b","exploration","route"),
             ("transfer_path_v161b","exploratory_control","relative"),
             ("transfer_confirm_v161c","replication","relative"),
             ("transfer_backward_v161d","exploration","budget"),
             ("transfer_backward_v161d","exploratory_control","back"),
             ("transfer_recheck_v161e","replication","back")]
    summary=[]
    sens=[]
    groups={}
    eps=1.e-8
    for name,role,arm in studies:
        folder=root/name
        cfg=json.loads((folder/"lock.json").read_text())
        label=cfg["version"]
        if role!="exploratory_control":
            assert arm==cfg["gate"]["primary"]
        orders=[o for o,s in cfg["pairs"]]
        seeds=[s for o,s in cfg["pairs"]]
        if role=="replication":
            for prev in groups.values():
                assert set(orders).isdisjoint(prev[0]) and set(seeds).isdisjoint(prev[1])
        elif role=="exploration" and groups:
            assert groups["v161"]==(orders,seeds)
        groups[label]=(orders,seeds)
        rows=read(folder,"streams")+read(folder,"external")
        data={(int(x["order"]),x["kind"],x["arm"]):x for x in rows}
        metrics=("old","new","avg","forget")
        def scores(key):
            return [{m:mean(float(data[o,k,key][m]) for k in ("cnn","transformer")) for m in metrics}
                    for o in orders]
        def estimate(z,m):
            return mean(y[m] for y in z)
        main=scores(arm)
        origin=scores("plain")
        adam=scores("base")
        old=estimate(main,"old")
        new=estimate(main,"new")
        oo=estimate(origin,"old")
        nn=estimate(origin,"new")
        diff=[(v["old"]-q["old"],v["new"]-q["new"]) for v,q in zip(main,origin)]
        count=sum(1 for x,y in diff if min(x,y)>eps)
        decisions=json.loads((folder/"results"/"decision.json").read_text())
        passed=sum(d["exploration_pass"] for d in decisions.values())
        tag=dict(version=label,role=role,arm=arm)
        summary.append(dict(**tag,orders=len(orders),gate_pass=passed if arm==cfg["gate"]["primary"] else "",
            old=old,new=new,avg=estimate(main,"avg"),forget=estimate(main,"forget"),
            old_vs_plain=old-oo,new_vs_plain=new-nn,avg_vs_plain=estimate(main,"avg")-estimate(origin,"avg"),
            both_up_vs_plain=count,old_vs_adam=old-estimate(adam,"old"),new_vs_adam=new-estimate(adam,"new"),
            retain_ratio=(old-estimate(adam,"old"))/(oo-estimate(adam,"old")),
            recover_ratio=(new-nn)/(estimate(adam,"new")-nn)))
        if role=="replication":
            for ref in ("base","plain","fogo"):
                comp=scores(ref)
                for i,o in enumerate(orders):
                    remaining=[j for j in range(len(orders)) if i!=j]
                    delta={m:mean(main[j][m]-comp[j][m] for j in remaining) for m in metrics}
                    sens.append(dict(**tag,reference=ref,omitted_order=o,omitted_seed=seeds[i],**delta))
    save("v161_series.csv",summary)
    save("v161_omission.csv",sens)


if __name__=="__main__":
    run()
