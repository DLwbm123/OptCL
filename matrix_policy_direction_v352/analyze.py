"""Compute transition returns within matched seeds. Keep reused controls identifiable."""
import importlib.util
import math
from pathlib import Path
from statistics import mean

here=Path(__file__).resolve().parent
out=here/"results"
previous=here.parent/"matrix_policy_transfer_v349"
study=here.parent/"matrix_policy_history_v350"/"results"
spec=importlib.util.spec_from_file_location("reduce_windows",previous/"analyze.py")
tools=importlib.util.module_from_spec(spec)
spec.loader.exec_module(tools)
read=tools.read
cfg=read(here/"plan.json")
rules=cfg["rules"]
metrics=("start","end","mean","evaluation","seen_old","old_drop","all_surfaces")
counters=("degenerate","same","mismatch","rejected_bound","changed")


def check_record(rec,prior):
    assert rec["parent"]==prior and rec["batches"]==cfg["windows"][rec["stage"]-1]
    if rec["stage"]==1:
        assert rec["rule"]=="tuned" and rec["parent"] is None
    if rec["rule"]=="turn":
        assert rec["stage"]>=2
        for m in rec["motion"]:
            assert m["count"]==rec["updates"]==sum(m[k] for k in counters)
            assert max(m["length_error"],m["work_error"])<cfg["writeback_tol"]
            assert m["bound_excess"]==0
            assert m["history_reduction"]+1.e-6*m["history_at_center"]+1.e-12>=m["offset_sq"]
    else:
        for m in rec["motion"]:
            assert m["count"]==rec["updates"]
            if rec["rule"]=="tuned":
                assert m["change_sq"]==0.
            if rec["stage"]>=2:
                assert m["active"]==(rec["updates"] if rec["rule"]=="full" else 0)


def blocks(seed,schedule):
    table=[]
    if not seed:
        baseline=read(study/"schedule.json")
        for j,(t,name,parent) in enumerate(baseline["order"]):
            if name in rules:
                r=read(study/f"run-{j}.json")
                assert [r["slot"],r["stage"],r["rule"],r["seed"]]==[j,t+1,name,0]
                check_record(r,parent)
                table.append((350,r))
    for j,(s,t,name,parent) in enumerate(schedule["order"]):
        if s!=seed:continue
        r=read(out/f"run-{j}.json")
        assert [r["slot"],r["stage"],r["rule"],r["seed"]]==[j,t+1,name,seed]
        assert r["seed_measure"]==cfg["seed_measure"]+seed*cfg["holdout_stride"]
        if t and parent!="source":
            prev=schedule["order"][parent]
            assert prev[:3]==[seed,t-1,"tuned" if t==1 else name]
        if parent=="source":
            assert not seed and t==1 and name=="turn"
        check_record(r,parent)
        table.append((352,r))
    table.sort(key=lambda z:(z[1]["stage"],rules.index(z[1]["rule"])))
    expected=[(1,"tuned")]+[(t,r) for t in (2,3) for r in rules]
    assert [(r["stage"],r["rule"]) for _,r in table]==expected
    return table


def main():
    plan=read(out/"schedule.json")
    assert plan["complete"] and plan["lengths"]==cfg["windows"]
    assert plan["extra"]==cfg["seeds"][1:1+len(plan["extra"])]
    assert read(out/"entry.json")["capacity"]>=read(out/"entry.json")["base_steps"]
    assert len(plan["extra"])*plan["budget"]["per_seed"]<=plan["budget"]["capacity"]
    compact=[]
    means=[]
    pairs=[]
    transitions=[]
    curve=[]
    scores=[]
    measures=[]
    details=[]
    audits=[]
    audit_by_layer=[]
    steps=train_s=eval_s=peak=0
    for seed in [0]+plan["extra"]:
        group=blocks(seed,plan)
        entries=[dict(r,slot=j) for j,(_,r) in enumerate(group)]
        conf=dict(cfg,seed=seed,frictions=cfg["friction_rows"][seed])
        curves,raw,evals,detail,_=tools.summarize(entries,conf,rules)
        curve.extend(dict(seed=seed,**z) for z in curves)
        for row in detail:
            version,src=group[row["slot"]]
            scores.append(dict(seed=seed,version=version,source_id=src["slot"],**row))
        for version,r in group:
            if version==352:
                steps+=r["steps"]
                train_s+=r["training_seconds"]
                eval_s+=r["evaluation_seconds"]
                peak=max(peak,r["sampled_mib"])
            for a in r["evaluation"]:
                ret,fwd,cost,touch,alive=a["means"]
                assert abs(ret-(fwd+alive-cost-touch))<.0002*max(1.,abs(fwd)+alive+cost+touch)
                measures.append(dict(seed=seed,rule=r["rule"],stage=r["stage"],surface=a["stage"],
                    episodes=len(a["episode_returns"]),mean=mean(a["episode_returns"]),progress=fwd,alive=alive,
                    forward_per_step=fwd/alive,action_cost=cost,contact=touch))
            if r["rule"]!="turn":continue
            motion=r["motion"]
            assert len(motion)==6
            for j,x in enumerate(motion):
                audit_by_layer.append(dict(seed=seed,stage=r["stage"],network="actor" if j<3 else "value",
                    layer=["input","hidden","output"][j%3],**x))
            def total(k):return sum(x[k] for x in motion)
            def peak_of(k):return max(x[k] for x in motion)
            audits.append(dict(seed=seed,stage=r["stage"],count=int(total("count")),
                **{k:int(total(k)) for k in counters},
                fraction=total("changed")/total("count"),
                relative_turn=math.sqrt(total("offset_sq")/total("center_sq")),
                history_reduction=total("history_reduction")/max(total("history_at_center"),1.e-30),
                length_error=peak_of("length_error"),work_error=peak_of("work_error"),
                quadratic_excess=peak_of("quadratic_excess"),bound_excess=peak_of("bound_excess")))
        for name in rules:
            selected=[z for z in detail if z["rule"]==name and z["stage"]>1]
            assert len(selected)==2
            means.append(dict(seed=seed,selection="development" if seed==0 else "repeat",rule=name,
                **{k:mean(v[k] for v in selected) for k in metrics},
                terminal=selected[-1]["all_surfaces"],terminal_old=selected[-1]["seen_old"],
                terminal_drop=selected[-1]["old_drop"],terminal_new=selected[-1]["evaluation"]))
        for name in rules[:-1]:
            for stage in (2,3):
                a,b=[next(z for z in detail if z["rule"]==k and z["stage"]==stage) for k in ("turn",name)]
                transitions.append(dict(seed=seed,stage=stage,against=name,**{k:a[k]-b[k] for k in metrics}))
                a,b=[next(r for _,r in group if r["rule"]==k and r["stage"]==stage) for k in ("turn",name)]
                for x,y in zip(a["evaluation"],b["evaluation"],strict=True):
                    d=[u-v for u,v in zip(x["episode_returns"],y["episode_returns"],strict=True)]
                    assert len(d)==cfg["holdout_episodes"] and x["stage"]==y["stage"]
                    details.append(dict(seed=seed,stage=stage,against=name,surface=x["stage"],
                        wins=sum(t>0 for t in d),ties=d.count(0.),mean=mean(d)))
            a,b=[next(r for r in means if r["seed"]==seed and r["rule"]==k) for k in ("turn",name)]
            pairs.append(dict(seed=seed,against=name,**{k:a[k]-b[k] for k in (*metrics,
                "terminal","terminal_old","terminal_drop","terminal_new")}))
    for group in ("development","repeat"):
        subset=[v for v in means if v["selection"]==group]
        if not subset:continue
        for name in rules:
            items=[v for v in subset if v["rule"]==name]
            compact.append(dict(selection=group,n=len(items),rule=name,**{k:mean(x[k] for x in items)
                         for k in (*metrics,"terminal","terminal_old","terminal_drop","terminal_new")}))
    assert steps==plan["budget"]["base_steps"]+len(plan["extra"])*plan["budget"]["per_seed"]
    for name,table in [("windows",scores),("curve",curve),("evaluation",measures),("seeds",means),
                       ("paired",pairs),("transitions",transitions),("initial_states",details),
                       ("direction",audits),("layers",audit_by_layer),("summary",compact)]:
        tools.write(out/(name+".csv"),table)
    print("New steps",steps,"training",train_s,"evaluation",eval_s,"max sampled MiB",peak)
    for r in compact:print(r["selection"],r["rule"],*[round(r[k],2) for k in
                    ("start","end","terminal","terminal_old","terminal_drop","terminal_new")])


if __name__=="__main__":
    main()
