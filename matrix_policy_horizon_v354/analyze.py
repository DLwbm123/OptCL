"""Score only phases with both continuations; distinguish the original and new windows."""
import importlib.util
import json
import math
from pathlib import Path
from statistics import mean

here=Path(__file__).resolve().parent
out=here/"results"
previous=here.parent/"matrix_policy_transfer_v349"
first=here.parent/"matrix_policy_history_v350"/"results"
spec=importlib.util.spec_from_file_location("metrics",previous/"analyze.py")
tools=importlib.util.module_from_spec(spec)
spec.loader.exec_module(tools)
read=tools.read
write=tools.write
cfg=read(here/"plan.json")
rules=cfg["rules"]


def complete_records():
    schedule=read(out/"schedule.json")
    status=read(out/"status.json")
    assert schedule["lengths"]==cfg["lengths"]
    selected=schedule["selected"]
    assert selected==next(k for k in cfg["horizons"] if schedule["costs"][str(k)]<=schedule["usable"])
    m=3+status["paired"]
    assert 3<m<=selected
    start=read(first/"schedule.json")
    assert start["lengths"]==cfg["lengths"][:3] and start["seed"]==0
    records=[]
    for j,(i,r,q) in enumerate(start["order"]):
        if r not in rules:continue
        d=read(first/f"run-{j}.json")
        assert (d["stage"],d["rule"],d["parent"])==(i+1,r,q)
        records.append((350,d))
    assert {r["rule"]:r["slot"] for _,r in records if r["stage"]==3}==cfg["source"]
    for j,(i,r,q) in enumerate(schedule["order"][:2*status["paired"]]):
        d=read(out/f"run-{j}.json")
        assert d["slot"]==j and (d["stage"],d["rule"],d["parent"])==(i+1,r,q)
        assert d["seed_measure"]==cfg["seed_measure"] and d["batches"]==cfg["lengths"][i]
        assert i==3+j//2 and r in rules
        if i==3:assert q==r
        else:assert schedule["order"][q][:2]==[i-1,r]
        records.append((354,d))
    records.sort(key=lambda x:(x[1]["stage"],rules.index(x[1]["rule"])))
    assert [(r["stage"],r["rule"]) for _,r in records]==[(1,"tuned")]+[
        (k,rule) for k in range(2,m+1) for rule in rules]
    return records,m


def policy_health(stages):
    """Descriptive check. The 8-D policy uses one diagonal standard deviation per action."""
    result=[]
    for r in stages:
        # Averaging log sigma across channels and updates yields a geometric mean.
        std=math.exp(r["entropy"]/8.-.5*(1.+math.log(2.*math.pi)))
        assert math.isfinite(std) and std>0
        alive=r["episode_length"]
        result.append(dict(rule=r["rule"],stage=r["stage"],mu=r["mu"],mean=r["mean"],
            progress=r["mean_forward"],survival=alive,control=r["mean_control"],contact=r["mean_contact"],
            speed=r["mean_forward"]/alive,control_per_step=r["mean_control"]/alive,
            kl=r["kl"],clipped=r["clipped"],entropy=r["entropy"],std_geomean=std,
            value_mse=r["vf_mse"]))
    return result


def main():
    data,m=complete_records()
    records=[dict(r,slot=j) for j,(_,r) in enumerate(data)]
    curve,_,_,complete,pairs=tools.summarize(records,cfg,rules)
    for r in complete:
        version,src=data[r["slot"]]
        r.update(version=version,source_id=src["slot"],origin="new" if version==354 else "earlier")
    measurements=[]
    changes=[]
    states=[]
    activity=[]
    scalar=[]
    details=[]
    previous_mass=None
    for version,r in data:
        stage=r["stage"]
        name=r["rule"]
        assert r["seed"]==cfg["seed"] and r["mu"]==cfg["frictions"][stage-1]
        assert len(r["motion"])==6
        for j,x in enumerate(r["motion"]):
            assert x["count"]==r["updates"]
            if name=="tuned":assert x["change_sq"]==x["active"]==0.
            else:assert name=="full" and x["active"]==r["updates"]
            changes.append(dict(rule=name,stage=stage,layer=j,active=x["active"],
                length_ratio=math.sqrt(x["actual_sq"]/max(1.e-30,x["proposal_sq"])),
                offset_ratio=math.sqrt(x["change_sq"]/max(1.e-30,x["proposal_sq"])),
                projected=x["proj"]/x["count"],positive=x["positive_after"]/max(1.e-30,x["work_scale"])))
        if name=="full":
            # The single left singular value penalizes every coordinate of a one-row update.
            assert previous_mass is not None and previous_mass>=0
            actual=r["motion"][5]
            ratio=math.sqrt(actual["actual_sq"]/max(1.e-30,actual["proposal_sq"]))
            scalar.append(dict(stage=stage,left_mass=previous_mass,
                exact_length_bound=1./(1.+cfg["penalty"]*previous_mass),
                measured_rms_ratio=ratio,proposal_sq=actual["proposal_sq"],actual_sq=actual["actual_sq"]))
        if stage==1 or name=="full":
            previous_mass=r["history"]["full"][5][4]
        if version==354:
            assert len(r["activation"])==4
            for a in r["activation"]:
                assert 0<=a["zero"]<=a["width"]==256 and a["observations"]==2048
                assert 0<=a["stable_rank"]<=256.0001
                activity.append(dict(rule=name,stage=stage,**a,quiet_fraction=a["zero"]/a["width"]))
        for z in r["evaluation"]:
            val,fwd,cost,touch,age=z["means"]
            actual=mean(z["episode_returns"])
            assert 0<age<=1000
            assert abs(val-(fwd+age-cost-touch))<.0002*max(1.,abs(fwd)+age+cost+touch)
            measurements.append(dict(rule=name,stage=stage,surface=z["stage"],mean=actual,alive=age,
                forward=fwd,speed=fwd/age,control=cost,contact=touch))
        states.append(dict(version=version,slot=r["slot"],stage=stage,rule=name,steps=r["steps"],
                    seconds=r["training_seconds"],evaluation_seconds=r["evaluation_seconds"],
                    sampled_mib=r["sampled_mib"],state_bytes=r["state_bytes"]))
    for stage in range(2,m+1):
        a,b=[next(x for x in records if x["stage"]==stage and x["rule"]==k) for k in rules]
        for x,y in zip(a["evaluation"],b["evaluation"],strict=True):
            d=[u-v for u,v in zip(x["episode_returns"],y["episode_returns"],strict=True)]
            assert x["stage"]==y["stage"] and len(d)==cfg["holdout_episodes"]
            details.append(dict(stage=stage,surface=x["stage"],delta=mean(d),wins=sum(t>0 for t in d),
                                ties=d.count(0.),n=len(d)))
    results=[]
    for scope,lo in [("new",4),("switches",2),("entire",1)]:
        for name in rules:
            rows=[x for x in complete if x["stage"]>=lo and x["rule"]==name]
            assert len(rows)==m-lo+1
            last=rows[-1]
            weighted=sum(r["episode_count"]*r["mean"] for r in rows)/sum(r["episode_count"] for r in rows)
            summary=dict(scope=scope,rule=name,first=lo,through=m,phases=len(rows),episode_weighted=weighted,
                     **{k:mean(a[k] for a in rows) for k in ("start","mean","end","evaluation","kl","clipped")},
                     old_at_end=last["seen_old"],drop_at_end=last["old_drop"],
                     current_at_end=last["evaluation"],all_at_end=last["all_surfaces"])
            results.append(summary)
    new=[r for r in states if r["version"]==354]
    assert sum(z["steps"] for z in new)==2*cfg["buffer"]*sum(cfg["lengths"][3:m])
    for name in rules:
        elapsed=sum(records[z["slot"]]["steps"] for z in complete if z["rule"]==name)
        assert elapsed==cfg["buffer"]*sum(cfg["lengths"][:m])
    deltas=[dict(scope=a["scope"],**{k:a[k]-b[k] for k in a if k not in
        ("scope","rule","first","through","phases")}) for a,b in zip(results[::2],results[1::2],strict=True)]
    for title,rows in (("curve",curve),("stages",complete),("transitions",pairs),("activity",activity),
                       ("layers",changes),("evaluation",measurements),("summary",results),("differences",deltas),
                       ("initial_states",details),("scalar_output",scalar),("sources",states),
                       ("policy_health",policy_health(complete))):
        write(out/(title+".csv"),rows)
    report=dict(completed=m,new_steps=sum(r["steps"] for r in new),total_per_branch=elapsed,
                training_seconds=sum(r["seconds"] for r in new),evaluation_seconds=sum(r["evaluation_seconds"] for r in new),
                peak_sampled_mib=max(r["sampled_mib"] for r in new),mean_delta=deltas[0]["mean"],
                higher=sum(r["mean"]>0 for r in pairs if r["stage"]>=4),distinct_training_seeds=1)
    (out/"totals.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(report)
    for r in results[:2]:print(r)


if __name__=="__main__":
    main()
