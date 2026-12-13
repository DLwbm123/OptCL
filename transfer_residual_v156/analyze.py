"""Read all stream aggregates and separate exploratory utility from mechanism evidence."""
import csv
import json
import runpy
from pathlib import Path
from statistics import mean


root=Path(__file__).resolve().parent
out=root/"results"
previous=runpy.run_path(str(root.parent/"transfer_memory_v155/analyze.py"))
readout=previous["readout"]
cfg=json.loads((root/"lock.json").read_text())
arms=cfg["arms"]
gate=cfg["gate"]
eps=gate["eps"]
primary=gate["primary"]
markers=("memory","safe_in","safe_out")


def save(name,rows):
    with (out/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def verify(tag,rec,cert,name,count):
    fractions=rec["fraction"]
    assert rec["active"]<=count and rec["norm_error"]<1.e-5
    assert 0<=rec["vs_reference"]<=count
    assert not rec["accepted"] or rec["native"]<=0.
    achieved=None
    if cert:
        assert 0.<=cert["lower"]<=cert["upper"]<=1.+eps
        if cert["degenerate"]:
            assert rec["actual"]==0.
        else:
            key=["teacher","new"]+cfg["channels"].get(name,[])
            scores=[fractions[k] for k in key]
            if name=="equal":
                achieved=min(scores)
            else:
                achieved=min(scores[:2])+sum(min(0.,d) for d in scores[2:])
            assert abs(achieved-cert["lower"])<1.e-4
            if rec["accepted"]:
                assert min(scores[:2])>=0 and (name!="equal" or min(scores)>=0)
    return dict(**tag,arm=name,accepted=rec["accepted"],planes=count,selected=rec["active"],
        changed=rec["vs_reference"],actual=rec["actual"],err=rec["norm_error"],native=rec["native"],
        lower=cert.get("lower"),upper=cert.get("upper"),iters=cert.get("iterations"),achieved=achieved,
        gap=cert["upper"]-cert["lower"] if cert else None,
        **{key:fractions[key] for key in sorted(fractions)})


def summarize(block):
    a=[r["delta_old"] for r in block]
    b=[r["delta_new"] for r in block]
    av=[r["delta_avg"] for r in block]
    ignore={"i","seed","kind","order","arm"}
    return dict(n=len(block),both_up=sum(min(x,y)>eps for x,y in zip(a,b)),
        neither_down=sum(min(x,y)>=-eps for x,y in zip(a,b)),
        balanced_up=sum(x>eps for x in av),worst_old=min(a),worst_new=min(b),worst_avg=min(av),
        **{"negative_"+k:sum(r["delta_"+k]< -eps for r in block)
           for k in ("old","new","new_within","new_cross")},
        **{k:mean(r[k] for r in block) for k in block[0] if k not in ignore})


def run():
    assert len(list(out.glob("pair-??.json")))==9
    pairs,solver,timing,events=[],[],[],[]
    for i in range(1,10):
        row=json.loads((out/f"pair-{i:02d}.json").read_text())
        assert row["i"]==i and row["split"]=="development"
        tag={k:row[k] for k in ("i","kind","order","seed")}
        assert tag["kind"]==cfg["settings"][(i-1)%3]
        assert [tag["order"],tag["seed"]]==cfg["pairs"][(i-1)//3]
        assert set(row["arms"])==set(arms)
        assert row["steps"]==cfg["steps"]["language" if tag["kind"]=="language" else "vision"]
        diagnostics=row["diagnostics"]
        p=row["plan"]
        records=p["records"]
        baseline=row["arms"]["base"]
        base=readout(baseline,baseline,tag["kind"])
        timing.append(dict(**tag,**p["memory"],memory_cosine=diagnostics["cosines"]["memory"]["raw"],
            proxy_cosine=diagnostics["cosines"]["proxy"]["raw"],
            **{k:v for k,v in row.items() if k.endswith("seconds") or k=="peak_mib"}))
        branch={}
        for name in arms:
            actual=readout(row["arms"][name],baseline,tag["kind"])
            diff={"delta_"+k:actual[k]-base[k] for k in previous["metrics"]}
            branch[name]=dict(**tag,arm=name,**actual,**diff,
                target_gain=diagnostics["conditional_gain"][name],
                check_sum=actual["check_within_lost"]+actual["check_cross_lost"],
                dev_sum=actual["new_within_lost"]+actual["new_cross_lost"])
            pairs.append(branch[name])
            if name!="base":
                rec=records[name]
                solver.append(verify(tag,rec,p["bounds"].get(name,{}),name,p["planes"]))
                if not rec["accepted"]:
                    assert actual==base
        def frac(a,k):
            return records[a]["fraction"][k]
        def contrast(b,k):
            return branch[primary][k]-branch[b][k]
        event=dict(**tag,changed=records[primary]["vs_reference"])
        for marker in markers:
            event["before_"+marker]=frac("maximin",marker)
            event["after_"+marker]=frac(primary,marker)
            event["trigger_"+marker]=frac("maximin",marker) is not None and frac("maximin",marker)< -eps
        for a in ("maximin","protect","retain"):
            for k in ("avg","old","old_within","new","new_within","new_cross","check_sum","dev_sum","target_gain"):
                event[k+"_vs_"+a]=contrast(a,k)
        events.append(event)
    summary,contrasts=[],[]
    for group in ["all"]+cfg["settings"]+[str(q[0]) for q in cfg["pairs"]]:
        def subset(name):
            return [r for r in pairs if r["arm"]==name and group in ("all",r["kind"],str(r["order"]))]
        for arm in arms:
            block=subset(arm)
            assert len(block)==(9 if group=="all" else 3)
            summary.append(dict(group=group,arm=arm,**summarize(block)))
            if arm==primary:
                continue
            for key in ("old","old_within","new","new_within","new_cross","avg","check_sum","dev_sum",
                        "check_within_lost","check_cross_lost","new_lost","new_won","target_gain"):
                delta=[x[key]-y[key] for x,y in zip(subset(primary),block)]
                contrasts.append(dict(group=group,ref=arm,metric=key,delta=mean(delta),
                    larger=sum(v>eps for v in delta),equal=sum(abs(v)<=eps for v in delta),
                    smaller=sum(v< -eps for v in delta)))
    table={r["arm"]:r for r in summary if r["group"]=="all"}
    groups={r["group"]:r for r in summary if r["arm"]==primary}
    main=table[primary]
    pos_models=sum(groups[m]["delta_avg"]>eps for m in cfg["settings"])
    pos_orders=sum(groups[str(p[0])]["delta_avg"]>eps for p in cfg["pairs"])
    keep=(main["delta_avg"]>eps and pos_models>=gate["positive_models"]
          and pos_orders>=gate["positive_orders"])
    triggers={k:sum(e["trigger_"+k] for e in events) for k in markers}
    mechanism=dict(
        memory=triggers["memory"]>0 and all(main["old_within"]>table[k]["old_within"]+eps and
            main["avg"]>=table[k]["avg"]-eps for k in gate["component_controls"]),
        boundaries=(triggers["safe_in"]+triggers["safe_out"]>0 and
            main["check_sum"]<table["retain"]["check_sum"]-eps and main["new"]>=table["retain"]["new"]-eps),
        one_sided=main["avg"]>table["equal"]["avg"]+eps)
    better={k:main["avg"]>table[k]["avg"]+eps for k in gate["references"]}
    decision=dict(primary=primary,positive_models=pos_models,positive_orders=pos_orders,
        exploratory=keep,triggers=triggers,mechanism=mechanism,average_over=better,
        replace=keep and all(mechanism.values()) and all(better.values()))
    for k,data in dict(paired=pairs,solver=solver,events=events,resources=timing,contrasts=contrasts,
                       summary=summary).items():
        save(k,data)
    (out/"decision.json").write_text(json.dumps(decision,indent=2,allow_nan=False)+"\n")
    print(decision)


if __name__=="__main__":
    run()
