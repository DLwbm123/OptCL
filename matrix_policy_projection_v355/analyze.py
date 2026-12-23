"""Align three trajectories without treating reused prefixes as new observations."""
import importlib.util
import json
from math import sqrt
from pathlib import Path
from statistics import mean

here=Path(__file__).resolve().parent
out=here/"results"
base=here.parent/"matrix_policy_horizon_v354"
spec=importlib.util.spec_from_file_location("prior",base/"analyze.py")
prior=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
tools=prior.tools
read,write,close=tools.read,tools.write,tools.close
cfg=read(here/"plan.json")
rules=["tuned","free","full"]
metrics=["start","mean","end","evaluation","seen_old","old_drop","all_surfaces"]
comparisons=[("full","free"),("free","tuned"),("full","tuned")]


def records():
    data,horizon=prior.complete_records()
    status=read(out/"status.json")
    schedule=read(out/"schedule.json")
    assert cfg["required_horizon"]==horizon==10
    assert schedule["seed"]==cfg["seed"]==0 and schedule["lengths"]==cfg["lengths"]
    timing=schedule["timing"]
    assert timing["feasible"] and timing["required"]<=timing["capacity"]
    assert status["finished"] and status["completed"]==7 and status["complete_stages"]==horizon
    assert schedule["order"]==[[i,"free","free" if i==3 else i-4] for i in range(3,horizon)]
    for j in (2,9):
        r=read(prior.first/f"run-{j}.json")
        assert r["rule"]=="free" and r["slot"]==j and r["parent"]==(0 if j==2 else 2)
        data.append((350,r))
    for j,(i,rule,parent) in enumerate(schedule["order"]):
        r=read(out/f"run-{j}.json")
        assert (r["slot"],r["rule"],r["stage"],r["parent"])==(j,rule,i+1,parent)
        assert r["seed_measure"]==cfg["seed_measure"] and len(r["activation"])==4
        assert not r["history"] and len(r["motion"])==6
        for m in r["motion"]:
            assert m["count"]==r["updates"] and m["active"]==0
            assert m["positive_ideal"]<=1.e-5*m["work_scale"]+1.e-12
        data.append((355,r))
    data.sort(key=lambda x:(x[1]["stage"],rules.index(x[1]["rule"])))
    assert [(r["stage"],r["rule"]) for _,r in data]==[(1,"tuned")]+[
        (i,k) for i in range(2,horizon+1) for k in rules]
    return data,horizon


def main():
    data,h=records()
    rows=[dict(r,slot=i) for i,(_,r) in enumerate(data)]
    _,_,evaluations,stages,_=tools.summarize(rows,cfg,rules)
    sources=[]
    motion=[]
    activity=[]
    for i,(version,r) in enumerate(data):
        assert r["batches"]==cfg["lengths"][r["stage"]-1]
        sources.append(dict(slot=i,version=version,source=r["slot"],rule=r["rule"],stage=r["stage"],
            steps=r["steps"],training_seconds=r["training_seconds"],evaluation_seconds=r["evaluation_seconds"],
            sampled_mib=r["sampled_mib"]))
        if r["stage"]==1:continue
        for layer,m in enumerate(r["motion"]):
            assert m["active"]==(m["count"] if r["rule"]=="full" else 0.)
            motion.append(dict(rule=r["rule"],stage=r["stage"],layer=layer,
                fraction=m["proj"]/m["count"],active=m["active"],count=m["count"],
                length_ratio=sqrt(m["actual_sq"]/max(1.e-30,m["proposal_sq"])),
                change_ratio=sqrt(m["change_sq"]/max(1.e-30,m["proposal_sq"]))))
        if r["stage"]>=4:
            for y in r["activation"]:
                assert y["width"]==256 and y["observations"]==2048 and 0<=y["zero"]<=256
                activity.append(dict(rule=r["rule"],stage=r["stage"],**y,quiet_fraction=y["zero"]/256.))
    added=[s for s in sources if s["version"]==355]
    assert sum(s["steps"] for s in added)==cfg["buffer"]*sum(cfg["lengths"][3:])==14000128
    by={(x["rule"],x["stage"]):x for x in stages}
    assert len(by)==h*len(rules)
    for k in rules:
        assert sum(rows[by[k,j]["slot"]]["steps"] for j in range(1,h+1))==20000768
    pairs=[]
    for j in range(2,h+1):
        for a,b in comparisons:
            pairs.append(dict(stage=j,rule=a,against=b,**{k:by[a,j][k]-by[b,j][k] for k in metrics}))
        for key in metrics:
            close(pairs[-1][key],pairs[-2][key]+pairs[-3][key])
    summary=[]
    changes=[]
    for scope,lo,hi in [("new",4,h),("observed",4,5),("later",7,h),("switches",2,h),("entire",1,h)]:
        group={}
        for name in rules:
            sample=[by[name,t] for t in range(lo,hi+1)]
            last=sample[-1]
            old_acq=mean(by[name,t]["evaluation"] for t in range(1,hi))
            acq=mean(by[name,t]["evaluation"] for t in range(1,hi+1))
            close(old_acq-last["seen_old"],last["old_drop"])
            close(acq-(hi-1)/hi*last["old_drop"],last["all_surfaces"])
            row={k:mean(x[k] for x in sample) for k in ("start","mean","end","evaluation","kl","clipped")}
            row.update(episode_weighted=sum(x["episode_count"]*x["mean"] for x in sample)/
                       sum(x["episode_count"] for x in sample),
                       old_initial=old_acq,old_final=last["seen_old"],old_drop=last["old_drop"],
                       acquisition=acq,current=last["evaluation"],terminal=last["all_surfaces"])
            group[name]=row
            summary.append(dict(scope=scope,rule=name,first=lo,through=hi,**row))
        for a,b in comparisons:
            diff={k:group[a][k]-group[b][k] for k in group[a]}
            retained=-(hi-1)/hi*diff["old_drop"]
            close(diff["terminal"],diff["acquisition"]+retained)
            changes.append(dict(scope=scope,rule=a,against=b,first=lo,through=hi,
                        higher=sum(by[a,t]["mean"]>by[b,t]["mean"] for t in range(lo,hi+1)),
                        retention_contribution=retained,**diff))
    for key in ("start","mean","end","evaluation","old_drop","terminal"):
        close(changes[0][key]+changes[1][key],changes[2][key])
    interventions=[]
    for name in ("free","full"):
        for label,indices in (("policy",range(3)),("value",range(3,6)),("value_output",[5]),("all",range(6))):
            parts=[r["motion"][j] for _,r in data if r["rule"]==name and r["stage"]>=4 for j in indices]
            def total(key):
                return sum(p[key] for p in parts)
            interventions.append(dict(rule=name,matrices=label,stages=h-3,calls=int(total("count")),
                projections=int(total("proj")),fraction=total("proj")/total("count"),
                length_ratio=sqrt(total("actual_sq")/total("proposal_sq")),
                change_ratio=sqrt(total("change_sq")/total("proposal_sq")),
                positive_proposal=total("positive_before")/total("work_scale"),
                positive_actual=total("positive_after")/total("work_scale")))
    for title,items in (("stages",stages),("transitions",pairs),("summary",summary),("differences",changes),
                        ("interventions",interventions),
                        ("sources",sources),("evaluation",evaluations),("layers",motion),("activity",activity),
                        ("policy_health",prior.policy_health(stages))):
        write(out/(title+".csv"),items)
    info=dict(completed=h,additional_steps=sum(x["steps"] for x in added),distinct_seeds=1,
              training_seconds=sum(x["training_seconds"] for x in added),
              evaluation_seconds=sum(x["evaluation_seconds"] for x in added),
              peak_sampled_mib=max(x["sampled_mib"] for x in added))
    (out/"totals.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
    print(info)
    for x in changes[:3]:print(x["rule"],x["against"],x["mean"],x["higher"],x["terminal"])


if __name__=="__main__":
    main()
