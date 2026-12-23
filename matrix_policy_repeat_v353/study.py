"""Paired comparison on the next prescribed seed, using two estimators from the first five-way test."""
from pathlib import Path
import sys
import time
import json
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
assert cfg["frictions"]==same["friction_rows"][cfg["seed"]]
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
    if idx=="source":
        return later/f"artifacts/state-{cfg['source_slot']}.pt"
    return here/f"artifacts/state-{idx}.pt"


def save_state(idx,model,opt,traces):
    dest=statefile(idx)
    tmp=dest.with_suffix(".part")
    torch.save(dict(model=model.state_dict(),moments=opt.state_dict(),traces=traces),tmp)
    tmp.replace(dest)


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
    del trainer
    model.zero_grad(set_to_none=True)
    traces,studied=opt.finish(n*U)
    save_state(slot,model,opt,traces)
    moments=sum(t.nbytes for s in opt.state.values() for t in s.values() if torch.is_tensor(t))
    hist={k:sum(t.nbytes for a,b in v for t in (a,b)) for k,v in traces.items()}
    record=dict(slot=slot,stage=idx+1,rule=rule,seed=seed,parent=parent,steps=n*B,batches=n,
                updates=n*U,training_seconds=dt,mu=cfg["frictions"][idx],unfinished=unfinished,
                trainable=sum(p.numel() for p in model.parameters()),state_bytes=moments+hist[rule],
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
    record["seed_measure"]=common.plan["seed_measure"]
    save(f"results/run-{slot}.json",record)


def budget():
    earlier=read(later/"results/schedule.json")
    assert cfg["seed"] in earlier["extra"] and earlier["complete"]
    assert earlier["order"][cfg["source_slot"]]==[cfg["seed"],0,"tuned",None]
    sps=[]
    for parent in (second,later):
        schedule=read(parent/"results/schedule.json")
        assert schedule["lengths"]==cfg["lengths"]
        for i in range(len(schedule["order"])):
            z=read(parent/f"results/run-{i}.json")
            sps.append(z["steps"]/z["training_seconds"])
    slow=min(sps)
    left=remaining()
    return dict(slowest=slow,seconds_left=int(left),required=sum(cfg["lengths"][x]*B for x,_,_ in cfg["order"]),
                capacity=int(max(0.,left-cfg["cutoff_seconds"])*slow*cfg["training_fraction"]))


def execute():
    output=here/"results/schedule.json"
    if not output.exists():
        record=dict(order=cfg["order"],lengths=cfg["lengths"],seed=cfg["seed"],budget=budget())
        save("results/schedule.json",record)
    else:
        record=read(output)
    print("schedule",record,flush=True)
    if record["budget"]["capacity"]<record["budget"]["required"]:
        print("insufficient time for both branches",flush=True)
        return
    w=World(Dynamics())
    for i,(phase,name,parent) in enumerate(record["order"]):
        dest=here/f"results/run-{i}.json"
        if dest.exists():
            r=read(dest)
            assert (r["stage"],r["rule"],r["parent"])==(phase+1,name,parent)
            continue
        one(w,i,phase,name,parent,cfg["lengths"])
        gc.collect()
    print("complete",resources(),flush=True)


stream=torch.cuda.Stream(priority=0)
with torch.cuda.stream(stream),wp.ScopedStream(wp.stream_from_torch(stream)):
    execute()
