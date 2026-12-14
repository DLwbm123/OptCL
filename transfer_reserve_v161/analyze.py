"""Paired outcomes and geometric diagnostics. Only aggregate records enter the analysis."""
from pathlib import Path
from statistics import mean,stdev
import csv
import math
import runpy

here=Path.cwd()
engine=runpy.run_path(str(here.parent/"transfer_competition_v160"/"analyze.py"))
cfg=engine["cfg"]
read,save=engine["read"],engine["save"]
orders=engine["orders"]
models=cfg["settings"]
groups=dict(vision=models[:2],all=models,**{name:[name] for name in models})
primary=cfg["gate"]["primary"]
eps=cfg["gate"]["eps"]
out=engine["out"]


def table(name):
    with (out/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def audit():
    replication=[]
    steps=[]
    panels=[]
    for i in range(1,3*len(orders)+1):
        tag=engine["identity"](i)
        file=f"pair-{i:02d}.json"
        item=read(out/file)
        if cfg.get("match"):
            ref=read(here.parent/cfg["match"]/"results"/file)
            assert tag.items()<=ref.items() and item["initial"]==ref["initial"]
            for arm in cfg.get("replicate",["base","integer_repair","joint_net","two","plain"]):
                same=item["arms"][arm]==ref["arms"][arm]
                counts=all(item["arms"][arm][s][k]==ref["arms"][arm][s][k]
                    for s in ("old","new","check") for k in ("correct","within","blocked","stolen"))
                assert arm!="base" or counts
                replication.append(dict(**tag,arm=arm,same=int(same),counts=int(counts)))
        ac=item["actions"]
        assert ac["fit"]["base"]==ac["adam_fit"]
        for arm,v in ac["fit"].items():
            def gain(source):
                r=ac["fit"][source]
                assert r["n"]==v["n"]==ac["start"]["n"]
                return 100*(v["correct"]-r["correct"])/v["n"]
            changes=[x-y for x,y in zip(v["odds"],ac["adam_fit"]["odds"])]
            panels.append(dict(**tag,arm=arm,correct=v["correct"],n=v["n"],delta=gain("joint_net"),
                vs_base=gain("base"),cost_in=changes[0],cost_out=changes[1]))
        for name,path in ac["steps"].items():
            used=last=0.
            history=path["history"]
            limit=cfg["updates"].get(name,cfg["max_updates"])
            assert 0<len(history)<=limit
            for j,x in enumerate(history,1):
                p=x["proof"]
                meta=x["certificate"]
                candidates=[a for a in cfg["angles"] if a+used<=cfg["cap_degrees"]]
                tests=x["trials"]
                assert candidates and [t["degrees"] for t in tests]==candidates[:len(tests)]
                accepted=[t for t in tests if t["accepted"]]
                assert len(accepted)<=1
                for t in tests:
                    assert t["norm_error"]<1.e-5 and t["orth"]<2.e-10
                    safe=(t["change"]["pressure"]<=last
                          and t["correct"]>=ac["start"]["correct"]-cfg["allow_miss"]
                          and t["ce"]<=ac["start"]["ce"]+cfg["delta_ce"])
                    assert t["accepted"]==safe
                if accepted:
                    t=accepted[0]
                    assert tests[-1]==t
                    used+=t["degrees"]
                    last=t["change"]["pressure"]
                else:
                    assert j==len(history) and (p["lower"]<=0 or len(tests)==len(candidates))
                margins={k:meta["selected"][k]-meta["pilot"][k] for k in ("pressure","teacher")}
                if meta["constrained"]:
                    assert min(margins.values())>=-cfg["cert_tolerance"]
                    if not meta["fallback"]:
                        assert abs(p["gap"])<=cfg["dual_tolerance"]
                        assert min(p["derivative"].values())>0
                row=dict(**tag,arm=name,iteration=j,tried=len(tests),accepted=int(bool(accepted)),
                    degrees=used,proxy=last,original=meta["pilot"]["pressure"],
                    old_slack=margins["pressure"],teacher_slack=margins["teacher"],
                    protected=int(meta["constrained"]),fallback=int(meta["fallback"]),reason=meta["reason"],
                    lower=p["lower"],gap=p["gap"],candidate_slack=(meta["trial"] or {}).get("slack"),
                    orth=max([t["orth"] for t in tests]+[0.]),
                    norm_error=max([t["norm_error"] for t in tests]+[0.]))
                steps.append(row)
            assert used==path["degrees"] and used<=cfg["cap_degrees"]
    if replication:
        save("replication",replication)
    save("panel",panels)
    save("steps",steps)
    return steps,panels


def behavior(steps,panels):
    runs=table("actions")
    fit={(r["arm"],r["i"]):r for r in panels}
    records=[]
    for group,kinds in groups.items():
        for name in cfg["goals"]:
            a=[r for r in runs if r["arm"]==name and r["kind"] in kinds]
            q=[r for r in steps if r["arm"]==name and r["kind"] in kinds]
            assert len(a)==len(orders)*len(kinds)
            counts=[sum(r["accepted"] for r in q if r["i"]==int(x["i"])) for x in a]
            row=dict(group=group,arm=name,n=len(a),moves=mean(counts),rest=counts.count(0),
                multi=sum(c>1 for c in counts),third=counts.count(3),solves=len(q),
                fallback=sum(z["fallback"] for z in q),trials=sum(z["tried"] for z in q),
                below_floor=sum(min(z["old_slack"],z["teacher_slack"]) < -cfg["cert_tolerance"] for z in q),
                min_slack=min(min(z["old_slack"],z["teacher_slack"]) for z in q),
                wrong=sum(float(r["old_proxy"])<0 and float(r["old_pressure"])>0 for r in a))
            for k in ("degrees","relative","a_delta","check","old","new","avg","old_blocked","new_blocked"):
                row[k]=mean(float(r[k]) for r in a)
            for k in ("delta","cost_in","cost_out"):
                row["fit_"+k]=mean(fit[name,int(r["i"])][k] for r in a)
            records.append(row)
    save("behavior",records)


def paired(db):
    effects=[]
    recovery=[]
    by_order=[]
    metrics=("initial","old","new","avg","forget","old_within","old_blocked","new_within","new_blocked")
    draws=engine["draws"]
    candidates=list(cfg["goals"])
    for group,kinds in groups.items():
        def values(name,key):
            return [mean(db[o,m,name][key] for m in kinds) for o in orders]
        def delta(name,ref,key):
            return [x-y for x,y in zip(values(name,key),values(ref,key))]
        def ci(values):
            sample=sorted(sum(values[j] for j in ids)/len(ids) for ids in draws)
            return [sample[math.ceil(p*len(sample))-1] for p in (.025,.975)]
        for arm in candidates:
            old,novel,avg=[mean(delta(arm,"base",k)) for k in ("old","new","avg")]
            gain=mean(delta("plain","base","old"))
            cost=mean(delta("base","plain","new"))
            scaled=lambda a,b:(a/b if b>eps else None)
            recovery.append(dict(group=group,arm=arm,less_forget=old,new_cost=-novel,avg_gain=avg,
                retained=scaled(old,gain),recovered=scaled(cost+novel,cost),
                delta_old=old-gain,delta_new=novel+cost,delta_avg=avg-mean(delta("plain","base","avg"))))
        pairs=[(primary,r) for r in ["base","plain","joint_net","fogo",*cfg["gate"]["controls"]]]
        pairs+=[(arm,r) for arm in candidates for r in ("plain","base","fogo")]
        for arm,ref in dict.fromkeys(pairs):
            if arm==ref or (ref=="fogo" and "language" in kinds):
                continue
            if arm!=primary and group!="vision" and ref!="plain":
                continue
            data={k:delta(arm,ref,k) for k in metrics}
            both=sum(x>eps and y>eps for x,y in zip(data["old"],data["new"]))
            for i,o in enumerate(orders):
                row={k:q[i] for k,q in data.items()}
                assert abs(row["old"]-row["old_within"]+row["old_blocked"])<eps
                assert abs(row["new"]-row["new_within"]+row["new_blocked"])<eps
                assert abs(row["initial"]-row["old"]-row["forget"])<eps
                if arm==primary or (group=="vision" and ref=="plain"):
                    by_order.append(dict(group=group,arm=arm,reference=ref,order=o,seed=cfg["pairs"][i][1],**row))
            for k,v in data.items():
                a=sum(x>eps for x in v)
                b=sum(x< -eps for x in v)
                intervals=(arm==primary and (
                    (ref in ("plain","base","fogo","joint_net") and k in metrics[1:5]) or
                    (group=="vision" and k!="initial")))
                lo,hi=ci(v) if intervals else (None,None)
                effects.append(dict(group=group,arm=arm,reference=ref,metric=k,delta=mean(v),sd=stdev(v),
                    above=a,tied=len(v)-a-b,below=b,both_above=both,lo=lo,hi=hi))
    save("effects",effects)
    save("recovery",recovery)
    save("paired",by_order)


def main():
    steps,panels=audit()
    db=engine["summarize"](engine["collect"]())
    engine["decision"](db)
    behavior(steps,panels)
    paired(db)


if __name__=="__main__":
    main()
