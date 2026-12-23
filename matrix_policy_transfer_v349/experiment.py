"""The same initial acquisition is used as the parent of both matrix continuations."""
import gc
import json
import math
import time
import torch
from common import plan,root,resources,remaining,save
from control import Pair,Trainer,World,make_update,evaluate,count_steps,B,U
from simulation import Dynamics

def lengths(n):
    a=math.ceil(plan["phase_steps"]/B)
    total=round(n/B)
    return [a,a,total-2*a] if n>=4500000 else [a,total-a]


def rollup(blocks):
    count=sum(r['sums'][5] for r in blocks)
    mean=[sum(r['sums'][i] for r in blocks)/count for i in range(5)] if count else None
    return dict(episodes=int(count),means=mean,
                steps=sum(r["end"]-r["start"] for r in blocks)*B)


def completed(slot):
    return (root/f"results/run-{slot}.json").exists()


def checkpoint(slot,net,opt):
    path=root/f"artifacts/state-{slot}.pt"
    temp=path.with_suffix(".partial")
    torch.save({"model":net.state_dict(),"optimizer":opt.state_dict()},temp)
    temp.replace(path)


def train_stage(w,idx,rule,lengths,parent,slot):
    seed=plan["seed"]
    n=lengths[idx]
    net=Pair(seed)
    opt=make_update(net,rule)
    if parent is not None:
        source=torch.load(root/f"artifacts/state-{parent}.pt",map_location="cuda",weights_only=True)
        net.load_state_dict(source['model'])
        opt.load_state_dict(source['optimizer'])
        if rule=="free":
            opt.param_groups[0]["penalty"]=0.
        if rule=="full":
            assert opt.param_groups[0]["penalty"]==plan["options"]["penalty"]
        del source
    w.reset(plan["frictions"][idx],77700+seed*100+idx)
    trainer=Trainer(w,net,opt,77800+seed*100+idx)
    steps_before=(sum(lengths[:idx])*U if rule=="tuned" else 0)
    if rule=="tuned" and idx:
        assert count_steps(opt)==steps_before
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    print("begin",slot,idx+1,n,"batches",resources(),flush=True)
    start=time.monotonic()
    early=round(plan["track_start"]/B)
    tail=round(plan["track_end"]/B)
    assert n>early+tail
    boundaries=sorted(set(range(14,n,14))|{early,n-tail,n})
    blocks=[]
    mem=[]
    a=0
    recent=0
    for b in boundaries:
        for _ in range(b-a):
            trainer.update()
        record=trainer.report(b-a)
        record.update(start=a,end=b)
        blocks.append(record)
        a=b
        if b-recent>=98 or b==n or b==14:
            assert count_steps(opt)==steps_before+b*U
            if rule!="tuned":
                active=sum(s.get("coeffs") is not None for s in opt.state.values())
                assert active==(6 if rule=="full" and idx else 0),active
            status=resources()
            mem.append(status['used_mib'])
            dt=time.monotonic()-start
            cur=rollup([z for z in blocks if z['start']>=recent])
            print("segment",slot,b,n,round(b*B/dt,2),"sps","episodes",cur["episodes"],"return",
                None if cur["means"] is None else round(cur["means"][0],2),
                "KL",round(record["logs"][2],5),"MiB",status["used_mib"],"left",status["remaining"],flush=True)
            save("artifacts/progress.json",dict(slot=slot,blocks=blocks,duration=dt,resources=status))
            recent=b
            if remaining()<360:
                raise TimeoutError("running time safeguard")
    dt=time.monotonic()-start
    unfinished=[int((w.age>0).sum()),int(w.age.sum())]
    del trainer
    net.zero_grad(set_to_none=True)
    assert all(torch.isfinite(p).all().item() for p in net.parameters())
    if rule!="tuned":
        state_bytes=opt.finish_task()
    else:
        state_bytes=sum(x.numel()*x.element_size() for s in opt.state.values() for x in s.values() if torch.is_tensor(x))
    checkpoint(slot,net,opt)
    stats=dict(slot=slot,rule=rule,stage=idx+1,parent=parent,seed=seed,steps=B*n,batches=n,
        updates=U*n,mu=plan["frictions"][idx],training_seconds=dt,state_bytes=state_bytes,
        trainable=sum(p.numel() for p in net.parameters()),unfinished=unfinished,
        early=rollup([z for z in blocks if z["end"]<=early]),
        late=rollup([z for z in blocks if z["start"]>=n-tail]),
        overall=rollup(blocks),blocks=blocks)
    assert stats["early"]["steps"]==B*early and stats["late"]["steps"]==B*tail
    before=time.monotonic()
    stats['evaluation']=[evaluate(w,net,i) for i in range(idx+1)]
    stats['evaluation_seconds']=time.monotonic()-before
    stats['pytorch_peak_bytes']=torch.cuda.max_memory_allocated()
    stats['sampled_mib']=max(mem+[resources()['used_mib']])
    print("done",slot,"online",stats["late"]["means"],"evaluation",
          [round(r['means'][0],2) for r in stats['evaluation']],flush=True)
    save(f"results/run-{slot}.json",stats)


def run():
    input_path=root/"results/timing.json"
    speed=json.loads(input_path.read_text())
    assert speed['eager_match'] and speed['advantage_test']
    n=speed['selected']
    assert n in plan['candidates'] and n<=speed['per_rule']
    spans=lengths(n)
    order=[(0,'full',None),(0,'tuned',None),(1,'full',0),(1,'free',0),(1,'tuned',1)]
    if len(spans)==3:
        order.extend([(2,'free',3),(2,'tuned',4),(2,'full',2)])
    print("schedule",spans,"total training steps",sum(spans[j]*B for j,_,_ in order),flush=True)
    save("results/schedule.json",dict(lengths=spans,order=order,seed=plan["seed"],batch=B,epochs=plan["epochs"]))
    sim=Dynamics()
    w=World(sim)
    for slot,(stage,rule,parent) in enumerate(order):
        if completed(slot):
            prior=json.loads((root/f"results/run-{slot}.json").read_text())
            assert prior['stage']==stage+1 and prior['rule']==rule and prior['batches']==spans[stage]
            continue
        train_stage(w,stage,rule,spans,parent,slot)
        gc.collect()
    print("complete",len(order),resources(),flush=True)
