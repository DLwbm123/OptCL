"""Timing-only preflight. This program does not initialize the simulator or CUDA."""
from pathlib import Path
import json
import time

here=Path(__file__).resolve().parent
first=here.parent/"matrix_policy_transfer_v349"
second=here.parent/"matrix_policy_history_v350"
later=here.parent/"matrix_policy_direction_v352"
long=here.parent/"matrix_policy_horizon_v354"
read=lambda f:json.loads(f.read_text())
cfg=read(here/"plan.json")


def check():
    base=read(long/"plan.json")
    for k in ("device","worlds","batch","gamma","gae","clip","epochs","buffer","phase_steps","seed","frictions",
              "rollout","holdout_episodes","track_start","track_end","seed_measure","rank","lengths","adam","max_seconds"):
        assert cfg[k]==base[k]
    assert (long/"run.exit").read_text().strip()=="0"
    status=read(long/"results/status.json")
    assert status["finished"] and status["complete_stages"]==status["selected"]==cfg["required_horizon"]==10
    source=cfg["source"]["free"]
    assert (second/f"artifacts/state-{source}.pt").is_file()
    origin=read(second/f"results/run-{source}.json")
    assert (origin["seed"],origin["stage"],origin["rule"])==(cfg["seed"],3,"free")
    rate={}
    eval_time=cfg["eval_min_seconds"]
    for rule,folders in (("free",(second,later)),("full",(long,))):
        steps=0
        duration=0.
        for folder in folders:
            count=len(read(folder/"results/schedule.json")["order"])
            for j in range(count):
                r=read(folder/f"results/run-{j}.json")
                if r["rule"]!=rule or r["stage"]<=1:continue
                steps+=r["steps"]
                duration+=r["training_seconds"]
                eval_time=max(eval_time,r["evaluation_seconds"]/r["stage"])
        assert steps==cfg["buffer"]*(sum(cfg["lengths"][3:]) if rule=="full" else 2*sum(cfg["lengths"][1:3]))
        rate[rule]=steps/duration
    n=cfg["required_horizon"]
    costs=[cfg["lengths"][k]*cfg["buffer"]/min(rate.values())+(k+1)*eval_time+cfg["stage_margin_seconds"]
           for k in range(3,n)]
    initial=int((first/"init.time").read_text())
    if (here/"init.time").exists():assert int((here/"init.time").read_text())==initial
    left=initial+cfg["max_seconds"]-time.time()
    usable=max(0.,left-cfg["cutoff_seconds"])*cfg["training_fraction"]
    return dict(seconds_left=int(left),capacity=usable,speed=rate,eval_cost=eval_time,costs=costs,
                required=sum(costs),feasible=sum(costs)<=usable)


if __name__=="__main__":
    print(json.dumps(check(),indent=2))
