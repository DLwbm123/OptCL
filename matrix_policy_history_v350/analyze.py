"""Recompute the same holdout metrics and aggregate the six-matrix diagnostics."""
import importlib.util
from pathlib import Path
import math
from statistics import mean

here=Path(__file__).resolve().parent
out=here/'results'
spec=importlib.util.spec_from_file_location("aggregate",here.parent/'matrix_policy_transfer_v349'/'analyze.py')
tools=importlib.util.module_from_spec(spec)
spec.loader.exec_module(tools)
tools.here,tools.out=here,out


def main():
    tools.main()
    p=tools.read(here/"plan.json")
    schedule=tools.read(out/"schedule.json")
    assert schedule["order"][0]==[0,"tuned",None]
    assert len(schedule["order"])==1+len(p["rules"])*(len(schedule["lengths"])-1)
    rows=[]
    motion=[]
    directions=[]
    rollouts=[]
    layers=[]
    bounds=[]
    for i,(stage,rule,parent) in enumerate(schedule["order"]):
        rec=tools.read(out/f"run-{i}.json")
        assert rec["parent"]==parent
        if stage==1:
            assert parent==0
        if stage==2:
            assert schedule["order"][parent][:2]==[1,rule]
        for kind,w in [("early",rec["early"]),("late",rec["late"]),("whole",rec["overall"])]+[
            ("evaluation",x) for x in rec["evaluation"]]:
            value,move,action,contact,survival=w["means"]
            assert 0<survival<=1000
            assert abs(value-(move+survival-action-contact))<.0002*max(1.,abs(move)+survival+action+contact)
            rollouts.append(dict(rule=rule,stage=stage+1,surface=w.get("stage",stage+1),window=kind,
                episodes=w.get("episodes",p["holdout_episodes"]),mean=value,alive=survival,progress=move,
                action_cost=action,contact_cost=contact,forward_per_step=move/survival))
        vectors=rec["motion"]
        assert len(vectors)==6
        if stage and rule in ("full","within","endpoint"):
            previous=tools.read(out/f"run-{parent}.json")
            mass=previous["history"][rule][5][4]
            limit=1./(1.+p["penalty"]*mass)
            v=vectors[5]
            ratio=math.sqrt(v["actual_sq"]/v["proposal_sq"])
            bounds.append(dict(rule=rule,stage=stage+1,source=parent,left_mass=mass,
                exact_length_bound=limit,measured_rms_ratio=ratio,
                proposal_sq=v["proposal_sq"],actual_sq=v["actual_sq"]))
        for j,item in enumerate(vectors):
            assert item["count"]==rec["updates"]
            assert item["active"]==(item["count"] if stage and rule in ("full","endpoint","within") else 0)
            if rule=="tuned":
                assert item["change_sq"]==0.
            else:
                assert item["positive_ideal"]<=1.e-5*item["work_scale"]+1.e-12
            motion.append(dict(stage=stage+1,rule=rule,index=j,**item))
            den=max(item["proposal_sq"],1.e-30)
            layers.append(dict(rule=rule,stage=stage+1,network="policy" if j<3 else "value",
                layer=("input","hidden","output")[j%3],
                retained_rms=math.sqrt(item["actual_sq"]/den),correction_rms=math.sqrt(item["change_sq"]/den),
                affected_fraction=item["proj"]/item["count"],
                work_before=item["work_before"],work_after=item["work_after"]))
        for name,info in rec["history"].items():
            assert len(info)==6 and all(len(x)==6 for x in info)
            for j,values in enumerate(info):
                directions.append(dict(stage=stage+1,rule=name,index=j,**dict(zip(
                    ('current_left','current_right','captured','agreement','stored_left','stored_right'),values,strict=True))))
        total={k:sum(item[k] for item in vectors) for k in vectors[0]}
        den=max(total['proposal_sq'],1.e-30)
        rows.append(dict(rule=rule,stage=stage+1,correction_rms=math.sqrt(total["change_sq"]/den),
            retained_rms=math.sqrt(total['actual_sq']/den),
            adjusted_fraction=total['proj']/total['count'],
            actual_positive_work_ratio=total['positive_after']/max(1.e-30,total['work_scale']),
            work_before=total['work_before'],work_after=total['work_after']))
    tools.write(out/"motion.csv",rows)
    tools.write(out/"matrices.csv",motion)
    tools.write(out/"directions.csv",directions)
    tools.write(out/"returns_by_component.csv",rollouts)
    tools.write(out/"layers.csv",layers)
    tools.write(out/"scalar_output.csv",bounds)
    pairs=[]
    for i,(stage,rule,parent) in enumerate(schedule["order"]):
        if rule!="full" or not stage:continue
        main=tools.read(out/f"run-{i}.json")
        for j,(s,r,q) in enumerate(schedule["order"]):
            if s!=stage or r=="full":continue
            other=tools.read(out/f"run-{j}.json")
            for a,b in zip(main["evaluation"],other["evaluation"],strict=True):
                ds=[u-v for u,v in zip(a["episode_returns"],b["episode_returns"],strict=True)]
                assert a["stage"]==b["stage"] and len(ds)==p["holdout_episodes"]
                pairs.append(dict(stage=s+1,against=r,surface=a["stage"],delta=mean(ds),
                                  wins=sum(x>0 for x in ds),ties=sum(x==0 for x in ds)))
    tools.write(out/"initial_states.csv",pairs)

if __name__=="__main__":
    main()
