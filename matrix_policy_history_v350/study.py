"""Use the same single-card simulator and on-policy training loop as v349."""
import os
import sys
import json
import time
import math
import gc
from pathlib import Path
here=Path(__file__).resolve().parent
previous=here.parent/"matrix_policy_transfer_v349"
sys.path.insert(1,str(previous))
import common
from common import save,remaining,resources
cfg=json.loads((here/"plan.json").read_text())
for k in ("device","worlds","batch","gamma","gae","clip","epochs","buffer","phase_steps",
          "frictions","seed","seed_measure","rollout","holdout_episodes","track_start","track_end"):
    assert cfg[k]==common.plan[k]
common.root=here
common.setup()

import torch
import warp as wp
import simulation
simulation.root=previous
from control import Pair,World,Trainer,evaluate,count_steps,B,U
from simulation import Dynamics
from experiment import rollup,lengths
from optimizer import HistoryAdam,POLICIES
assert list(POLICIES)==cfg["rules"] and U==160 and B==2048


def get_opt(net,rule,stage):
    return HistoryAdam(net.parameters(),rule,stage,cfg["adam"],cfg["penalty"],cfg["rank"])


@torch.no_grad()
def verify_shapes():
    """Identical writes for a convolution kernel and its matrix representation."""
    gen=torch.Generator(device="cuda").manual_seed(211115)
    w=torch.randn(16,8,3,3,generator=gen,device="cuda")
    flat=w.flatten(1).clone()
    old=None
    priors={}
    for phase in range(2):
        opt=HistoryAdam([w,flat],"full",phase,cfg["adam"])
        if old is not None:
            opt.load_state_dict(old)
        opt.open(priors)
        for i in range(4):
            g=torch.randn(w.shape,generator=gen,device="cuda")
            w.grad=g
            flat.grad=g.flatten(1).clone()
            opt.step()
            torch.testing.assert_close(w.flatten(1),flat,atol=1.e-7,rtol=1.e-6)
        priors,_=opt.finish(4)
        assert count_steps(opt)==4*(phase+1)
        old=opt.state_dict()


def timing(world):
    from control import make_update
    from optimizer import DIAG
    verify_shapes()
    # The first trajectory is the untouched Adam proposal plus read-only motion statistics.
    net=Pair(212901)
    ref=Pair(212901)
    opt=get_opt(net,"tuned",0)
    regular=make_update(ref,"tuned")
    opt.open({})
    gen=torch.Generator(device="cuda").manual_seed(812190)
    for j in range(2):
        for p,q in zip(net.parameters(),ref.parameters(),strict=True):
            p.grad=torch.randn(p.shape,device="cuda",generator=gen)
            q.grad=p.grad.clone()
        opt.step()
        regular.step()
        for p,q in zip(net.parameters(),ref.parameters(),strict=True):
            assert torch.equal(p,q)
    assert not any(opt.diagnostics[:,DIAG.index("change_sq")].tolist())
    pilot_net=Pair(887733)
    base=get_opt(pilot_net,"tuned",0)
    base.open({})
    world.reset(cfg["frictions"][0],887734)
    tr=Trainer(world,pilot_net,base,887735)
    for _ in range(6):
        tr.update()
    tr.report(6)
    assert count_steps(base)==U*6
    at_end,_=base.finish(U*6)
    del tr
    import copy
    times={}
    for rule in POLICIES:
        model=Pair(887733)
        model.load_state_dict(pilot_net.state_dict())
        trial=get_opt(model,rule,1)
        trial.load_state_dict(copy.deepcopy(base.state_dict()))
        trial.open(at_end)
        world.reset(cfg["frictions"][1],887736)
        tr=Trainer(world,model,trial,887737)
        tr.update()
        tr.report(1)
        torch.cuda.synchronize()
        start=time.monotonic()
        for _ in range(5):
            tr.update()
        tr.report(5)
        torch.cuda.synchronize()
        times[rule]=5*B/(time.monotonic()-start)
        assert count_steps(trial)==12*U
        _,data=trial.finish(U*6)
        if rule in ("full","within","endpoint"):
            assert sum(x["active"] for x in data["motion"])==6*6*U
            assert sum(x["change_sq"] for x in data["motion"])>0
        print("speed",rule,round(times[rule],1),resources(),flush=True)
        del tr,model,trial
        gc.collect()
    slow=min(times.values())
    budget=slow*max(0.,remaining()-240)*cfg["training_fraction"]
    n=next((k for k in cfg["candidate_schedules"]
            if cfg["phase_steps"]+len(POLICIES)*(k-cfg["phase_steps"]) <= budget),0)
    row=dict(timing=times,selected=n,threshold=budget,initial_equal=True,kernel_view_equal=True,**resources())
    save("results/timing.json",row)
    print("planned",row,flush=True)
    return n


def save_state(idx,model,opt,traces):
    dest=here/f"artifacts/state-{idx}.pt"
    tmp=dest.with_suffix(".part")
    torch.save(dict(model=model.state_dict(),moments=opt.state_dict(),traces=traces),tmp)
    tmp.replace(dest)


def one(world,slot,idx,rule,parent,spans):
    seed=cfg["seed"]
    model=Pair(seed)
    opt=get_opt(model,rule,idx)
    if parent is not None:
        source=torch.load(here/f"artifacts/state-{parent}.pt",map_location="cuda",weights_only=True)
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
    save(f"results/run-{slot}.json",record)


def execute():
    sim=Dynamics()
    world=World(sim)
    timing_file=here/"results/timing.json"
    n=json.loads(timing_file.read_text())["selected"] if timing_file.is_file() else timing(world)
    if n==0:
        print("insufficient wall time for paired comparison")
        return
    assert n in cfg["candidate_schedules"]
    stages=lengths(n)
    order=[(0,'tuned',None)]
    for i in range(1,len(stages)):
        for r in (POLICIES if i%2 else reversed(POLICIES)):
            j=0 if i==1 else next(j for j,(a,b,_) in enumerate(order) if a==i-1 and b==r)
            order.append((i,r,j))
    save("results/schedule.json",dict(order=order,lengths=stages,seed=cfg["seed"],batch=B,epochs=cfg["epochs"]))
    print("schedule",stages,"steps",sum(stages[j]*B for j,_,_ in order),flush=True)
    for i,(stage,rule,parent) in enumerate(order):
        data=here/f"results/run-{i}.json"
        if data.exists():
            old=json.loads(data.read_text())
            assert (old["stage"],old["rule"],old["parent"])==(stage+1,rule,parent)
            continue
        one(world,i,stage,rule,parent,stages)
        gc.collect()
    print("complete",resources(),flush=True)


stream=torch.cuda.Stream(priority=0)
with torch.cuda.stream(stream),wp.ScopedStream(wp.stream_from_torch(stream)):
    execute()
