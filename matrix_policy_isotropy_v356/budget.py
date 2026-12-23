"""Select one time-feasible fork using durations only."""
from pathlib import Path
import json
import time

here=Path(__file__).resolve().parent
first=here.parent/"matrix_policy_transfer_v349"
parent=here.parent/"matrix_policy_horizon_v354"
last=here.parent/"matrix_policy_projection_v355"
read=lambda f:json.loads(f.read_text())
cfg=read(here/"plan.json")


def check():
    src=read(parent/"plan.json")
    for k in ("device","worlds","batch","gamma","gae","clip","epochs","buffer","phase_steps","seed","frictions",
              "rollout","holdout_episodes","track_start","track_end","seed_measure","rank","penalty","lengths","adam","max_seconds"):
        assert cfg[k]==src[k]
    n=cfg["required_horizon"]
    for prior in (parent,last):
        assert (prior/"run.exit").read_text().strip()=="0"
        status=read(prior/"results/status.json")
        assert status["finished"] and status["complete_stages"]==n==10
    for stage in cfg["forks"]:
        slot=cfg["source"][str(stage)]
        assert (parent/f"artifacts/state-{slot}.pt").is_file()
        state=read(parent/f"results/run-{slot}.json")
        assert (state["rule"],state["stage"],state["seed"])==("full",stage,cfg["seed"])
    controls=read(parent/"results/schedule.json")["order"]
    rec=[read(parent/f"results/run-{j}.json") for j,(idx,rule,ref) in enumerate(controls) if idx>=6 and rule=="full"]
    assert [r["stage"] for r in rec]==[7,8,9,10]
    speed=sum(r["steps"] for r in rec)/sum(r["training_seconds"] for r in rec)
    eval_time=max(cfg["eval_min_seconds"],max(r["evaluation_seconds"]/r["stage"] for r in rec))
    expense=[k*eval_time+cfg["stage_margin_seconds"]+cfg["buffer"]*cfg["lengths"][k-1]/speed for k in range(7,11)]
    costs={str(k):sum(expense[k-6:]) for k in cfg["forks"]}
    initial=int((first/"init.time").read_text())
    if (here/"init.time").exists():assert int((here/"init.time").read_text())==initial
    left=initial+cfg["max_seconds"]-time.time()
    available=max(0.,left-cfg["cutoff_seconds"])*cfg["training_fraction"]
    fork=next((i for i in cfg["forks"] if costs[str(i)]<=available),None)
    return dict(seconds_left=int(left),capacity=available,speed=speed,eval_cost=eval_time,
                costs=costs,expense=expense,fork=fork,feasible=fork is not None)


if __name__=="__main__":
    print(check())
