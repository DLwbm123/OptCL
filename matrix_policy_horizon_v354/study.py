"""Continue two archived policies on their original sequence with unchanged training rules."""
from pathlib import Path
import sys
import time
import json
import math
import gc

here=Path(__file__).resolve().parent
previous=here.parent/"matrix_policy_transfer_v349"
second=here.parent/"matrix_policy_history_v350"
later=here.parent/"matrix_policy_direction_v352"
sys.path[1:1]=[str(second),str(previous)]
from common import save,remaining,resources
import common
read=lambda p:json.loads(p.read_text())
cfg=read(here/"plan.json")
ref=read(second/"plan.json")
same=read(later/"plan.json")
for k in ("adam","device","worlds","batch","gamma","gae","clip","epochs","buffer","phase_steps",
          "rollout","holdout_episodes","track_start","track_end","penalty","rank"):
    assert cfg[k]==ref[k]==same[k],k
assert cfg["frictions"][:3]==same["friction_rows"][cfg["seed"]]==ref["frictions"]
assert cfg["seed_measure"]==same["seed_measure"]+cfg["seed"]*same["holdout_stride"]
common.plan.update(seed=cfg["seed"],frictions=cfg["frictions"],seed_measure=cfg["seed_measure"])
common.root=here
common.setup()
import torch
import warp as wp
import simulation
simulation.root=previous
from control import Pair,World,Trainer,evaluate,count_steps,B,U
from simulation import Dynamics
from experiment import rollup
from optimizer import HistoryAdam
assert U==160 and B==2048


def get_opt(model,rule,stage):
    return HistoryAdam(model.parameters(),rule,stage,cfg["adam"],cfg["penalty"],cfg["rank"])


def statefile(idx):
    if isinstance(idx,str):
        return second/f"artifacts/state-{cfg['source'][idx]}.pt"
    return here/f"artifacts/state-{idx}.pt"


def save_state(idx,model,opt,traces):
    dest=statefile(idx)
    tmp=dest.with_suffix(".part")
    torch.save(dict(model=model.state_dict(),moments=opt.state_dict(),traces=traces),tmp)
    tmp.replace(dest)


@torch.no_grad()
def activation_summary(trainer,model):
    # Statistics only, from the just-consumed on-policy batch. No further training on it.
    rows=[]
    for label,network in [("policy",model.actor),("value",model.val)]:
        y=trainer.x.flatten(0,1)
        assert y.shape==(B,111) and y.is_cuda
        for i in (0,2):
            y=network[i+1](network[i](y))
            assert y.shape==(B,256) and y.is_cuda
            zero=int((y.amax(0)==0).sum())
            z=y.double()
            gram=z.T@z
            vals=torch.linalg.eigvalsh(gram)
            mass=float(gram.trace())
            sr=mass/max(float(vals[-1]),1.e-30)
            assert math.isfinite(sr) and 0.<=sr<=256.00001
            rows.append(dict(network=label,layer=i//2+1,zero=zero,width=y.size(1),stable_rank=sr,
                             energy=mass,observations=B))
    return rows

def one(world,slot,idx,rule,parent,spans):
    seed=cfg["seed"]
    model=Pair(seed)
    opt=get_opt(model,rule,idx)
    if parent is not None:
        source=torch.load(statefile(parent),map_location="cuda",weights_only=True)
        model.load_state_dict(source["model"])
        opt.load_state_dict(source["moments"])
        assert count_steps(opt)==U*sum(spans[:idx])
        opt.open(source["traces"])
        del source
    else:
        opt.open({})
    n=spans[idx]
    world.reset(cfg["frictions"][idx],77700+seed*100+idx)
    trainer=Trainer(world,model,opt,77800+seed*100+idx)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    print("begin",slot,idx+1,n,resources(),flush=True)
    start=time.monotonic()
    early=round(cfg["track_start"]/B)
    tail=round(cfg["track_end"]/B)
    assert n>=early+tail
    gates=sorted(set(range(14,n,14))|{early,n-tail,n})
    previous_b=recent=0
    blocks=[]
    mem=[]
    for b in gates:
        for _ in range(b-previous_b):
            trainer.update()
        window=trainer.report(b-previous_b)
        window.update(start=previous_b,end=b)
        blocks.append(window)
        previous_b=b
        if b-recent>=98 or b==14 or b==n:
            assert count_steps(opt)==U*(sum(spans[:idx])+b)
            assert int(opt.tick)==b*U
            status=resources()
            mem.append(status["used_mib"])
            dt=time.monotonic()-start
            segment=rollup([z for z in blocks if z["start"]>=recent])
            print("segment",slot,b,n,round(b*B/dt,2),"sps","episodes",segment["episodes"],"return",
                None if segment["means"] is None else round(segment["means"][0],2),
                "KL",round(window['logs'][2],6),"MiB",status["used_mib"],"left",status['remaining'],flush=True)
            save("artifacts/progress.json",dict(slot=slot,blocks=blocks,duration=dt,resources=status))
            recent=b
            if remaining()<360:
                raise TimeoutError("wall time safeguard")
    dt=time.monotonic()-start
    assert all(torch.isfinite(x).all().item() for x in model.parameters())
    unfinished=[int((world.age>0).sum()),int(world.age.sum())]
    activation=activation_summary(trainer,model)
    del trainer
    model.zero_grad(set_to_none=True)
    traces,studied=opt.finish(n*U)
    save_state(slot,model,opt,traces)
    moments=sum(t.nbytes for s in opt.state.values() for t in s.values() if torch.is_tensor(t))
    hist={k:sum(t.nbytes for a,b in v for t in (a,b)) for k,v in traces.items()}
    record=dict(slot=slot,stage=idx+1,rule=rule,seed=seed,parent=parent,steps=n*B,batches=n,
                updates=n*U,training_seconds=dt,mu=cfg["frictions"][idx],unfinished=unfinished,
                trainable=sum(p.numel() for p in model.parameters()),state_bytes=moments+hist.get(rule,0),
                factor_bytes=hist,blocks=blocks,overall=rollup(blocks),**studied,
                early=rollup([x for x in blocks if x["end"]<=early]),
                late=rollup([x for x in blocks if x["start"]>=n-tail]))
    a=time.monotonic()
    record["evaluation"]=[evaluate(world,model,t) for t in range(idx+1)]
    record["evaluation_seconds"]=time.monotonic()-a
    record["pytorch_peak_bytes"]=torch.cuda.max_memory_allocated()
    record["sampled_mib"]=max(mem+[resources()["used_mib"]])
    print("done",slot,"online",record["late"]["means"],"evaluation",
          [round(v["means"][0],2) for v in record["evaluation"]],flush=True)
    record["activation"]=activation
    record["seed_measure"]=common.plan["seed_measure"]
    save(f"results/run-{slot}.json",record)


def estimate():
    speed={}
    costs=[]
    for rule in cfg["rules"]:
        count=0
        duration=0.
        for path in (second,later):
            entries=read(path/"results/schedule.json")["order"]
            for i in range(len(entries)):
                r=read(path/f"results/run-{i}.json")
                if r["stage"] not in (2,3) or r["rule"]!=rule:continue
                count+=r["steps"]
                duration+=r["training_seconds"]
                costs.append(r["evaluation_seconds"]/r["stage"])
        assert count>=sum(cfg["lengths"][1:3])*B
        speed[rule]=count/duration
    for name,slot in cfg["source"].items():
        src=read(second/f"results/run-{slot}.json")
        assert src["stage"]==3 and src["rule"]==name and src["seed"]==cfg["seed"]
        assert src["mu"]==cfg["frictions"][2] and statefile(name).is_file()
    return dict(speed=speed,eval_cost=max(cfg["eval_min_seconds"],max(costs)))


def stage_cost(idx,timing):
    return sum(cfg["lengths"][idx]*B/timing["speed"][name]+(idx+1)*timing["eval_cost"]+
               cfg["stage_margin_seconds"] for name in cfg["rules"])


def schedule(horizon):
    todo=[]
    latest={k:k for k in cfg["rules"]}
    for idx in range(3,horizon):
        seq=cfg["rules"] if idx%2 else reversed(cfg["rules"])
        for rule in seq:
            todo.append([idx,rule,latest[rule]])
            latest[rule]=len(todo)-1
    return todo


def initial_plan():
    measured=estimate()
    times={str(k):sum(stage_cost(t,measured) for t in range(3,k)) for k in cfg["horizons"]}
    left=remaining()
    capacity=max(0.,left-cfg["cutoff_seconds"])*cfg["training_fraction"]
    longest=next((k for k in cfg["horizons"] if times[str(k)]<=capacity),0)
    return dict(lengths=cfg["lengths"],order=schedule(longest),seed=cfg["seed"],timing=measured,
                costs=times,seconds_left=int(left),usable=capacity,selected=longest)


def capacity(stage,index,original):
    speed=dict(original["speed"])
    cost=original["eval_cost"]
    if index:
        for j in (index-2,index-1):
            old=read(here/f"results/run-{j}.json")
            rule=old["rule"]
            speed[rule]=min(speed[rule],old["steps"]/old["training_seconds"])
            cost=max(cost,old["evaluation_seconds"]/old["stage"])
    budget=dict(speed=speed,eval_cost=cost)
    usable=max(0.,remaining()-cfg["cutoff_seconds"])*cfg["training_fraction"]
    return dict(stage=stage+1,usable=usable,cost=stage_cost(stage,budget),**budget)


def execute():
    dest=here/"results/schedule.json"
    if not dest.exists():
        save("results/schedule.json",initial_plan())
    plan=read(dest)
    print("schedule",plan,flush=True)
    if not plan["selected"]:return
    assert plan["order"]==schedule(plan["selected"])
    w=World(Dynamics())
    status=here/"results/status.json"
    gates=read(status)["gates"] if status.exists() else []
    completed=0
    for slot,(stage,name,parent) in enumerate(plan["order"]):
        run=here/f"results/run-{slot}.json"
        if run.exists():
            r=read(run)
            assert (r["stage"],r["rule"],r["parent"])==(stage+1,name,parent)
        else:
            if slot%2==0:
                gate=capacity(stage,slot,plan["timing"])
                gates.append(gate)
                print("gate",gate,flush=True)
                save("results/status.json",dict(gates=gates,paired=completed//2,finished=False))
                if gate["usable"]<gate["cost"]:break
            one(w,slot,stage,name,parent,cfg["lengths"])
            gc.collect()
        completed+=1
        save("results/status.json",dict(gates=gates,paired=completed//2,finished=False))
    save("results/status.json",dict(gates=gates,paired=completed//2,finished=True,
         selected=plan["selected"],complete_stages=3+completed//2))
    print("complete",completed,resources(),flush=True)


stream=torch.cuda.Stream(priority=0)
with torch.cuda.stream(stream),wp.ScopedStream(wp.stream_from_torch(stream)):
    execute()
