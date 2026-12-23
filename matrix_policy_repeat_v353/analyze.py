"""Reassemble all six policies on each of two independent training conditions."""
from pathlib import Path
from statistics import mean
import importlib.util

here=Path(__file__).resolve().parent
out=here/"results"
parent=here.parent/"matrix_policy_direction_v352"
spec=importlib.util.spec_from_file_location("earlier",parent/"analyze.py")
earlier=importlib.util.module_from_spec(spec)
spec.loader.exec_module(earlier)
read=earlier.read
write=earlier.tools.write
cfg=read(here/"plan.json")
original=["tuned","free","full","within","endpoint"]
rules=original+["turn"]
metrics=["start","end","mean","terminal","old","drop","new"]
labels=dict(start="early",end="late",mean="online",terminal="terminal",old="old",drop="net_drop",new="new")


def eligible(seed,common,plan):
    records=earlier.blocks(seed,common)
    path=out if seed else earlier.study
    schema=plan if seed else read(path/"schedule.json")
    for i,(stage,name,ref) in enumerate(schema["order"]):
        if name not in cfg["rules"]:continue
        row=read(path/f"run-{i}.json")
        assert [row["seed"],row["slot"],row["stage"],row["rule"],row["parent"]]==[seed,i,stage+1,name,ref]
        assert row["batches"]==cfg["lengths"][stage]
        if seed:
            assert row["seed_measure"]==cfg["seed_measure"]
        if stage==1:
            assert ref==("source" if seed else 0)
        else:
            assert schema["order"][ref][:2]==[1,name]
        for item in row["motion"]:
            assert item["count"]==item["active"]==row["updates"]
        records.append((353 if seed else 350,row))
    records.sort(key=lambda x:(x[1]["stage"],rules.index(x[1]["rule"])))
    needed=[(1,"tuned")]+[(t,k) for t in (2,3) for k in rules]
    assert [(z["stage"],z["rule"]) for _,z in records]==needed
    return records


def main():
    results=[]
    pairs=[]
    checks=[]
    phases=[]
    evals=[]
    raw_sources=[]
    budgets=read(out/"schedule.json")
    assert budgets["budget"]["capacity"]>=budgets["budget"]["required"]
    common=read(parent/"results/schedule.json")
    assert cfg["seed"]==1 and cfg["seed"] in common["extra"]
    for seed in [0,cfg["seed"]]:
        data=eligible(seed,common,budgets)
        active=dict(cfg,seed=seed,frictions=earlier.cfg["friction_rows"][seed])
        obj=[dict(v,slot=j) for j,(_,v) in enumerate(data)]
        _,_,_,full,_=earlier.tools.summarize(obj,active,rules)
        for j,(version,v) in enumerate(data):
            raw_sources.append(dict(seed=seed,slot=j,version=version,source=v["slot"],stage=v["stage"],
                rule=v["rule"],steps=v["steps"],seconds=v["training_seconds"],evaluation_seconds=v["evaluation_seconds"],
                sampled_mib=v["sampled_mib"]))
            for a in v["evaluation"]:
                ret,fwd,cost,touch,alive=a["means"]
                assert abs(ret-fwd-alive+cost+touch)<.0002*max(1.,abs(fwd)+alive+cost+touch)
                evals.append(dict(seed=seed,version=version,rule=v["rule"],stage=v["stage"],
                    surface=a["stage"],ret=mean(a["episode_returns"]),forward=fwd,alive=alive,
                    speed=fwd/alive,action_cost=cost,contact=touch))
        phases.extend(dict(seed=seed,**r) for r in full)
        each={}
        for name in rules:
            x=[r for r in full if r["rule"]==name and r["stage"]>1]
            assert len(x)==2
            final=x[-1]
            rec=dict(seed=seed,rule=name,**{k:mean(r[k] for r in x) for k in ("start","end","mean")},
                     terminal=final["all_surfaces"],old=final["seen_old"],drop=final["old_drop"],
                     new=final["evaluation"])
            earlier.tools.close(rec["terminal"],(2.*rec["old"]+rec["new"])/3.)
            each[name]=rec
            results.append(rec)
        for name in rules:
            for reference in ("tuned","free","endpoint","within"):
                if name==reference:continue
                a,b=each[name],each[reference]
                pairs.append(dict(seed=seed,rule=name,against=reference,**{k:a[k]-b[k] for k in metrics}))
        for name,key in [("within","terminal"),("endpoint","start")]:
            controls=[k for k in original if k!=name]
            top=max(controls,key=lambda k:each[k][key])
            value=each[name][key]
            checks.append(dict(seed=seed,condition="selection" if not seed else "replication",
                rule=name,metric=key,value=value,best_other=top,other_value=each[top][key],
                delta=value-each[top][key],ahead=int(value>each[top][key])))
    total=[]
    for name in rules:
        items=[r for r in results if r["rule"]==name]
        assert len(items)==2
        total.append(dict(rule=name,**{k:mean(t[k] for t in items) for k in metrics}))
    added=[r for r in raw_sources if r["version"]==353]
    assert sum(r["steps"] for r in added)==budgets["budget"]["required"]
    for name,rows in (("seeds",results),("summary",total),("paired",pairs),("decisions",checks),
                      ("stages",phases),("evaluation",evals),("sources",raw_sources)):
        write(out/(name+".csv"),rows)
    print("training and evaluation seconds",sum(r["seconds"]+r["evaluation_seconds"] for r in added),
          "peak sampled MiB",max(r["sampled_mib"] for r in added))
    for item in checks:print(item)
    for r in total:
        print(r["rule"],*(round(r[k],2) for k in metrics))


if __name__=="__main__":
    main()
