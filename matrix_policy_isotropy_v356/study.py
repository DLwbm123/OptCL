"""Paired fork of the original long trajectory, changing only the isotropic metric floor."""
from pathlib import Path
import sys
import time
import json
import math
import gc
from budget import check, parent as archive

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
from geometry import DirectionalHistory
assert U==160 and B==2048


def get_opt(model,rule,stage):
    return DirectionalHistory(model.parameters(),rule,stage,cfg["adam"],cfg["penalty"],cfg["rank"])


def statefile(idx):
    if isinstance(idx,str):
        return archive/f"artifacts/state-{cfg['source'][idx]}.pt"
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


def execute():
    dest=here/"results/schedule.json"
    if not dest.exists():
        timing=check()
        print("schedule",timing,flush=True)
        fork=timing["fork"]
        order=[] if not fork else [[i,"full",str(fork) if i==fork else i-fork-1] for i in range(fork,10)]
        save("results/schedule.json",dict(timing=timing,seed=cfg["seed"],order=order,lengths=cfg["lengths"]))
    plan=read(dest)
    timing=plan["timing"]
    if not timing["feasible"]:return
    fork=timing["fork"]
    assert fork in cfg["forks"] and len(plan["order"])==10-fork
    w=World(Dynamics())
    status=here/"results/status.json"
    gates=read(status)["gates"] if status.exists() else []
    completed=0
    for slot,(stage,name,parent) in enumerate(plan["order"]):
        dest=here/f"results/run-{slot}.json"
        if not dest.exists():
            sec=timing["expense"][stage-6]
            if slot:
                prev=read(here/f"results/run-{slot-1}.json")
                sec=max(sec,cfg["lengths"][stage]*B*prev["training_seconds"]/prev["steps"]+
                        (stage+1)*max(timing["eval_cost"],prev["evaluation_seconds"]/stage)+cfg["stage_margin_seconds"])
            available=max(0.,remaining()-cfg["cutoff_seconds"])*cfg["training_fraction"]
            gates.append(dict(slot=slot,stage=stage+1,required=sec,capacity=available))
            save("results/status.json",dict(completed=completed,gates=gates,finished=False))
            if available<sec:break
            one(w,slot,stage,name,parent,cfg["lengths"])
            gc.collect()
        rec=read(dest)
        assert [rec["stage"],rec["rule"],rec["parent"]]==[stage+1,name,parent]
        assert len(rec["floors"])==6
        assert [d["layer"] for d in rec["floors"] if d["left_floor"]>0 or d["right_floor"]>0]==[5]
        assert rec["floors"][5]["kept_left"]==0. and rec["floors"][5]["kept_right"]>0.
        completed+=1
        save("results/status.json",dict(completed=completed,gates=gates,finished=False))
    save("results/status.json",dict(completed=completed,gates=gates,finished=True,complete_stages=fork+completed))
    print("complete",completed,resources(),flush=True)


stream=torch.cuda.Stream(priority=0)
with torch.cuda.stream(stream),wp.ScopedStream(wp.stream_from_torch(stream)):
    execute()
