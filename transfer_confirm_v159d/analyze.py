"""Independent confirmation. The discovery data are never pooled into the primary estimate."""
from pathlib import Path
import csv
import json
import math
import random
import runpy
from statistics import mean

root=Path(__file__).resolve().parent
previous=root.parent/"transfer_joint_v159c"
source=runpy.run_path(str(previous/"analyze.py"),init_globals=dict(experiment_root=root))
save,cfg,out=source["save"],source["cfg"],source["out"]
eps=cfg["gate"]["eps"]
reader=source["reader"]
main=cfg["gate"]["primary"]
h=cfg["gate"]["reference"]
references=("base",h,"pool","net","protected","cross_entropy","joint_ce","joint")
num_boot=20000
seed=198765


def table(name,study=root):
    with (study/"results"/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def index(name,study=root):
    rows=table(name,study)
    result={(int(x["order"]),x["kind"],x["arm"]):x for x in rows}
    assert len(result)==len(rows)
    return result


def boot_indices(n):
    gen=random.Random(seed)
    return [gen.choices(range(n),k=n) for _ in range(num_boot)]


def uncertainty(y,draws):
    # Inverse empirical CDF with nearest rank. Each entry in y is a complete class order.
    n=len(y)
    assert all(math.isfinite(x) for x in y)
    dist=sorted(sum(y[i] for i in d)/n for d in draws)
    def q(frac):
        return dist[math.ceil(frac*len(dist))-1]
    loo=[mean(y[:i]+y[i+1:]) for i in range(n)]
    return dict(estimate=mean(y),lo=q(.025),hi=q(.975),loo_min=min(loo),loo_max=max(loo),
                order_up=sum(v>eps for v in y),order_down=sum(v< -eps for v in y))


def resample():
    assert main=="joint_net"
    orders=[i for i,seed_key in cfg["pairs"]]
    kinds=cfg["settings"]
    assert len(orders)==12 and len(kinds)==3
    idx=index("paired")
    assert len(idx)==36*len(cfg["arms"])
    draws=boot_indices(len(orders))
    stats=[]
    paired=[]
    for ref in references:
        for model in ["all",*kinds]:
            names=kinds if model=="all" else [model]
            data=[]
            for j in orders:
                row=dict(against=ref,model=model,order=j,seed=idx[j,names[0],main]["seed"])
                for key in ("old","new","avg"):
                    vals=[]
                    for kind in names:
                        a,b=idx[j,kind,main],idx[j,kind,ref]
                        assert a["seed"]==b["seed"]==row["seed"]
                        vals.append(float(a[key])-float(b[key]))
                    row[key]=mean(vals)
                assert abs(row["avg"]-(row["old"]+row["new"])/2.)<eps
                paired.append(row)
                data.append(row)
            for key in ("old","new","avg"):
                result=uncertainty([x[key] for x in data],draws)
                stats.append(dict(against=ref,model=model,metric=key,n=len(data),**result))
    # Verify against an independent calculation using all the branch contrasts.
    compare={(r["group"],r["against"]):r for r in table("contrasts")}
    leave=table("leave_order_out")
    for item in stats:
        ref,k,model=item["against"],item["metric"],item["model"]
        assert abs(item["estimate"]-float(compare[model,ref][k]))<eps
        if model=="all":
            vals=[float(r[k]) for r in leave if r["against"]==ref]
            assert abs(item["loo_min"]-min(vals))<eps and abs(item["loo_max"]-max(vals))<eps
    save("by_order",paired)
    save("sensitivity",stats)


def follow():
    transition=index("transitions")
    finite=index("finite")
    records=[]
    for j,seed_key in cfg["pairs"]:
        for model in cfg["settings"]:
            def take(name):
                return transition[j,model,name],finite[j,model,name]
            t,a=take(main)
            _,b=take(h)
            row=dict(order=j,seed=seed_key,kind=model,cohort=t["cohort"],moved=int(t["moved"]))
            for key in ("teacher_gain","old_ce_gain","old","new","avg","new_lost","new_won",
                        "new_cross","new_within","check","risk"):
                row[key]=float(t[key])
            row["within_stream"]=int(row["old"]>=-eps and row["new"]>eps)
            row["old_ce_better_old_lower"]=int(row["old_ce_gain"]>eps and row["old"]< -eps)
            row["two_panels_up"]=int(row["check"]>eps and row["new"]>eps)
            for p in ("risk","check","new"):
                for suffix in ("net","tight","boundary","credit"):
                    key=p+"_"+suffix
                    row[key+"_gain"]=float(b[key])-float(a[key]) if suffix!="credit" else float(a[key])-float(b[key])
                for suffix in ("h_lost","h_won"):
                    key=p+"_"+suffix
                    row[key]=float(t[key])
                assert abs(row[p+"_net_gain"]-row[p+"_tight_gain"]-row[p+"_credit_gain"])<eps
                assert abs(row[p]-row[p+"_h_won"]+row[p+"_h_lost"])<eps
            for key in ("teacher_gain","risk","risk_net_gain"):
                assert row[key]>=-eps
            assert abs(row["new"]-row["new_won"]+row["new_lost"])<eps
            if not row["moved"]:
                assert all(abs(row[k])<eps for k in ("old","new","risk","check","teacher_gain","old_ce_gain"))
            records.append(row)
    assert len(records)==36
    save("tracking",records)
    groups=[]
    for group,block in reader["groups"](records):
        entry=dict(group=group,n=len(block))
        for k in list(block[0])[4:]:
            v=[r[k] for r in block]
            entry[k]=mean(v)
            entry[k+"_up"]=sum(x>eps for x in v)
            entry[k+"_down"]=sum(x< -eps for x in v)
        groups.append(entry)
    save("tracking_summary",groups)


def discovery_check():
    # Separate estimates for the discovery and confirmation data. No joint ranking.
    records=[]
    for folder,stage in ((previous,"discovery"),(root,"confirmation")):
        pairs=index("paired",folder)
        for model in ["all",*cfg["settings"]]:
            for ref in references:
                keys=[(n,k) for n,k,name in pairs if name==main and (model=="all" or k==model)]
                row=dict(stage=stage,model=model,against=ref,n=len(keys))
                for key in ("old","new","avg","check","risk","new_lost","new_won","new_cross"):
                    values=[float(pairs[n,k,main][key])-float(pairs[n,k,ref][key]) for n,k in keys]
                    row[key]=mean(values)
                    row[key+"_up"]=sum(v>eps for v in values)
                    row[key+"_down"]=sum(v< -eps for v in values)
                records.append(row)
    save("replication",records)


def partition():
    """Disjoint endpoint errors, distinguished from actual inter-model transitions."""
    obs=index("paired")
    def cases(row,key):
        a=float(row[key])
        i=float(row[key+"_within"])
        o=float(row[key+"_cross"])
        result=dict(correct=a,within_only=o-a,outside_only=i-a,both=100.-o-i+a)
        assert min(result.values())>=-eps and abs(sum(result.values())-100.)<eps
        return result
    rows=[]
    for arm in (main,"net","protected","cross_entropy","joint_ce","joint"):
        for ref in ("base",h):
            for key in ("old","risk","check","new"):
                for model in ("all",*cfg["settings"]):
                    matched=[(obs[j,m,arm],obs[j,m,ref]) for j,_ in cfg["pairs"]
                             for m in cfg["settings"] if model=="all" or m==model]
                    old,new=zip(*[(cases(b,key),cases(a,key)) for a,b in matched])
                    result=dict(arm=arm,against=ref,panel=key,model=model,n=len(matched))
                    for k in old[0]:
                        diff=[a[k]-b[k] for a,b in zip(new,old)]
                        result[k]=mean(diff)
                        result[k+"_up"]=sum(v>eps for v in diff)
                        result[k+"_down"]=sum(v< -eps for v in diff)
                    assert abs(sum(result[k] for k in old[0]))<eps
                    rows.append(result)
    save("partition",rows)


def original():
    """Post-hoc coverage audit, restricted to objectives available in every study."""
    studies=[root.parent/x for x in ("transfer_boundary_v159","transfer_signed_v159b")]+[previous,root]
    orders=set()
    rows=[]
    for label,folder in zip(("v159","v159b","v159c","v159d"),studies):
        post=index("finite",folder)
        paired=index("paired",folder)
        seen={j for j,m,k in post}
        assert seen.isdisjoint(orders)
        orders.update(seen)
        for j in sorted(seen):
            for model in cfg["settings"]:
                for name in (h,"pool","predicted","boundary","cross_entropy"):
                    a=post[j,model,name]
                    for other in ("base",h,"cross_entropy"):
                        if name==other:
                            continue
                        b=post[j,model,other]
                        assert a["seed"]==b["seed"]
                        row=dict(study=label,model=model,arm=name,against=other,order=j,
                                 moved=int(paired[j,model,name]["changed"])>0)
                        for k in ("old","new","avg","new_lost","new_won","new_within","new_cross",
                                  "risk_boundary","check_boundary","new_boundary"):
                            row[k]=float(a[k])-float(b[k])
                        assert abs(row["new"]-row["new_won"]+row["new_lost"])<eps
                        rows.append(row)
    assert len(orders)==30
    stats=[]
    for stage in ("v159","v159b","v159c","v159d","all"):
        for model in ("all",*cfg["settings"]):
            for arm,ref in sorted(set((r["arm"],r["against"]) for r in rows)):
                block=[r for r in rows if r["arm"]==arm and r["against"]==ref and
                       (model=="all" or model==r["model"]) and (stage=="all" or r["study"]==stage)]
                if stage=="all":
                    assert len(block)==(90 if model=="all" else 30)
                summary=dict(study=stage,model=model,arm=arm,against=ref,n=len(block),
                           changed_from_h=sum(x["moved"] for x in block) if arm not in (h,"pool") else "",
                           all_q_lower=sum(all(x[p+"_boundary"]< -eps for p in ("risk","check","new")) for x in block),
                           q_lower_new_lower=sum(x["new_boundary"]< -eps and x["new"]< -eps for x in block),
                           old_held_new_up=sum(x["old"]>=-eps and x["new"]>eps for x in block))
                for k in ("old","new","avg","new_lost","new_won","new_within","new_cross",
                          "risk_boundary","check_boundary","new_boundary"):
                    vals=[x[k] for x in block]
                    summary[k]=mean(vals)
                    summary[k+"_up"]=sum(v>eps for v in vals)
                    summary[k+"_down"]=sum(v< -eps for v in vals)
                stats.append(summary)
    save("original",stats)


def run():
    runpy.run_path(str(root/"check.py"))["compare"]()
    reader["run"]()
    runpy.run_path(str(source["prev"]/"audit.py"))["run"](root)
    source["summarize"](*source["extract"]())
    follow()
    resample()
    discovery_check()
    partition()
    original()
    all_decisions=json.loads((out/"decision.json").read_text())
    assert set(all_decisions)==set(cfg["cohorts"])
    for label,d in all_decisions.items():
        obs=next(r for r in table("tracking_summary") if r["group"]==label)
        assert abs(d["new_vs_H"]-float(obs["new"]))<eps and abs(d["old_vs_H"]-float(obs["old"]))<eps
        print(label,"gate",d["exploration_pass"],"tradeoff",d["tradeoff"],"changed",d["changed"])


if __name__=="__main__":
    run()
