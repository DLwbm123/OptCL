"""Separate the shared prefix from the paired effects of a single modification."""
from pathlib import Path
import importlib.util
import json
import math
from statistics import mean

here=Path(__file__).resolve().parent
out=here/"results"
base=here.parent/"matrix_policy_horizon_v354"
spec=importlib.util.spec_from_file_location("source",base/"analyze.py")
source=importlib.util.module_from_spec(spec)
spec.loader.exec_module(source)
read,write,tools=source.read,source.write,source.tools
cfg=read(here/"plan.json")
names=["original","directional"]


def main():
    plan=read(out/"schedule.json")
    status=read(out/"status.json")
    timing=plan["timing"]
    fork=timing["fork"]
    assert timing["feasible"] and fork==next(f for f in cfg["forks"] if timing["costs"][str(f)]<=timing["capacity"])
    assert status["finished"] and status["complete_stages"]==10 and status["completed"]==10-fork
    assert plan["order"]==[[i,"full",str(fork) if i==fork else i-fork-1] for i in range(fork,10)]
    data,h=source.complete_records()
    original=[r for _,r in data if r["rule"]=="full" or r["stage"]==1]
    assert h==len(original)==10 and original[fork-1]["slot"]==cfg["source"][str(fork)]
    trial=[]
    floors=[]
    for j,(i,rule,parent) in enumerate(plan["order"]):
        r=read(out/f"run-{j}.json")
        assert [r["stage"],r["parent"],r["slot"],r["rule"]]==[i+1,parent,j,rule]
        assert r["seed_measure"]==cfg["seed_measure"]==original[i]["seed_measure"]
        assert r["steps"]==original[i]["steps"]==cfg["lengths"][i]*cfg["buffer"]
        assert r["seed"]==original[i]["seed"]==cfg["seed"] and r["mu"]==original[i]["mu"]
        previous=trial[-1] if j else original[fork-1]
        assert len(r["floors"])==6
        for k,x in enumerate(r["floors"]):
            assert x["layer"]==k
            a,b=previous["history"]["full"][k][4:6]
            tools.close(a,x["left_mass"])
            tools.close(b,x["right_mass"])
            assert x["right_floor"]==0. and x["kept_right"]==x["right_mass"]
            if k==5:
                assert x["rows"]==1 and x["cols"]==256 and x["kept_left"]==0.
                assert x["left_floor"]==x["left_mass"]>0. and x["kept_right"]>0
            else:
                assert x["left_floor"]==0. and x["kept_left"]==x["left_mass"]
            floors.append(dict(stage=i+1,**x))
        trial.append(r)
    arms=[original,original[:fork]+trial]
    stages=[]
    activation=[]
    layers=[]
    evaluation=[]
    origins=[]
    summary=[]
    first=mean(r["evaluation"][-1]["means"][0] for r in original[:fork])
    def score(record):
        return mean(record["episode_returns"])
    for name,records in zip(names,arms,strict=True):
        assert [r["stage"] for r in records]==list(range(1,11))
        _,_,_,detail,_=tools.summarize([dict(x,slot=i) for i,x in enumerate(records)],cfg,["full"])
        window=detail[fork:]
        total=sum(x["steps"] for x in records)
        assert total==20000768 and len(window)==10-fork
        for d,r in zip(window,records[fork:],strict=True):
            stages.append(dict(d,rule=name,slot=r["slot"]))
            origins.append(dict(rule=name,stage=r["stage"],slot=r["slot"],version=354 if name=="original" else 356,
                                steps=r["steps"],seconds=r["training_seconds"],eval_seconds=r["evaluation_seconds"],
                                sampled_mib=r["sampled_mib"]))
            assert len(r["motion"])==6 and len(r["activation"])==4
            for layer,x in enumerate(r["motion"]):
                assert x["count"]==x["active"]==r["updates"]
                assert x["positive_ideal"]<=1.e-5*x["work_scale"]+1.e-12
                layers.append(dict(rule=name,stage=r["stage"],layer=layer,
                    retained=math.sqrt(x["actual_sq"]/x["proposal_sq"]),projected=x["proj"]/x["count"],
                    positive=x["positive_after"]/max(1.e-30,x["work_scale"])))
            for a in r["activation"]:
                activation.append(dict(rule=name,stage=r["stage"],**a,quiet_fraction=a["zero"]/a["width"]))
            for x in r["evaluation"]:
                evaluation.append(dict(rule=name,stage=r["stage"],surface=x["stage"],mean=score(x)))
        final=records[-1]["evaluation"]
        old=mean(score(v) for v in final[:fork])
        current=score(final[-1])
        all_mean=mean(score(v) for v in final)
        after=mean(score(v) for v in final[fork:])
        tools.close((fork*old+(10-fork)*after)/10,all_mean)
        tools.close(window[-1]["all_surfaces"],all_mean)
        tools.close(first,mean(d["evaluation"] for d in detail[:fork]))
        summary.append(dict(rule=name,fork=fork,first_new=fork+1,
             **{k:mean(d[k] for d in window) for k in ("mean","start","end","evaluation","kl","clipped")},
             old_at_fork=detail[fork-1]["all_surfaces"],old_final=old,old_drop=first-old,
             after_final=after,current=current,terminal=all_mean,
             online_weighted=sum(d["episode_count"]*d["mean"] for d in window)/sum(d["episode_count"] for d in window)))
    changes=[]
    for j in range(10-fork):
        a,b=stages[10-fork+j],stages[j]
        assert a["stage"]==b["stage"]==j+fork+1
        changes.append(dict(stage=a["stage"],**{key:a[key]-b[key] for key in
                     ("mean","start","end","evaluation","all_surfaces","seen_old","old_drop")}))
    a,b=summary[1],summary[0]
    delta={key:a[key]-b[key] for key in a if key not in ("rule","fork","first_new")}
    tools.close(delta["old_drop"],-delta["old_final"])
    tools.close(delta["mean"],mean(v["mean"] for v in changes))
    assert delta["old_at_fork"]==0.
    extra=[r for r in origins if r["version"]==356]
    totals=dict(fork=fork,steps_added=sum(r["steps"] for r in extra),seconds=sum(r["seconds"] for r in extra),
                eval_seconds=sum(r["eval_seconds"] for r in extra),peak_sampled_mib=max(r["sampled_mib"] for r in extra),
                higher=sum(x["mean"]>0 for x in changes))
    assert totals["steps_added"]==cfg["buffer"]*sum(cfg["lengths"][fork:])
    for fname,items in (("summary",summary),("difference",[delta]),("stages",stages),("transitions",changes),
            ("evaluation",evaluation),("layers",layers),("floors",floors),("sources",origins),
            ("activity",activation),("policy_health",source.policy_health(stages))):
        write(out/(fname+".csv"),items)
    (out/"totals.json").write_text(json.dumps(totals,indent=2,allow_nan=False)+"\n")
    print(totals)
    print(delta)


if __name__=="__main__":
    main()
