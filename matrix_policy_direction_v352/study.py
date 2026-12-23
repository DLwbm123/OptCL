"""First pair with a saved acquisition. Additional seeds use complete four-way comparisons."""
import gc
import json
import sys
import math
import time
from pathlib import Path

here=Path(__file__).resolve().parent
previous=here.parent/"matrix_policy_transfer_v349"
second=here.parent/"matrix_policy_history_v350"
sys.path[1:1]=[str(second),str(previous)]
import common
from common import save,resources,remaining

cfg=json.loads((here/"plan.json").read_text())
base=json.loads((second/"plan.json").read_text())
for k in ("adam","device","worlds","batch","gamma","gae","clip","epochs","buffer","phase_steps",
          "seed_measure","rollout","holdout_episodes","track_start","track_end","penalty","rank"):
    assert cfg[k]==base[k],k
assert cfg["friction_rows"][0]==base["frictions"]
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
from rotation import DirectionAdam,metric,constrain
assert U==cfg["span"] and B==2048


def configure(seed):
    cfg["seed"]=seed
    cfg["frictions"]=cfg["friction_rows"][seed]
    common.plan.update(seed=seed,frictions=cfg["frictions"],
                       seed_measure=cfg["seed_measure"]+seed*cfg["holdout_stride"])


def get_opt(model,rule,stage):
    if rule!="turn":
        return HistoryAdam(model.parameters(),rule,stage,cfg["adam"],cfg["penalty"],cfg["rank"])
    assert stage>0
    return DirectionAdam(model.parameters(),cfg["adam"],cfg["span"],cfg["rank"],cfg["penalty"],
                         cfg["writeback_tol"],cfg["guard_eps"])


@torch.no_grad()
def verify():
    from lib.optimizer import descent
    gen=torch.Generator(device="cuda").manual_seed(887531)
    def rand(*dims):
        return torch.randn(*dims,device="cuda",generator=gen)
    rows=[]
    for m,n in [(1,256),(8,256),(256,111),(256,256),(192,1)]:
        a=rand(m,min(m,8))/math.sqrt(m*max(1,min(m,8)))
        b=rand(n,min(n,8))/math.sqrt(n*max(1,min(n,8)))
        for case in ("generic","zero_grad","zero_proposal","empty","parallel"):
            w=rand(m,n)*.08
            prop=w+rand(m,n)*1.e-5-w
            g=rand(m,n)
            if case=="zero_grad":g.zero_()
            if case=="zero_proposal":prop.zero_()
            if case=="parallel":g.copy_(-prop)
            geo=metric(a,b,0. if case=="empty" else cfg["penalty"],cfg["guard_eps"])
            write,s,t=constrain(w,prop,g,geo,cfg["writeback_tol"])
            raw_ref=w+descent(prop,g,None)[0]
            ref=raw_ref-w
            if case in ("empty","zero_proposal"):assert torch.equal(write,raw_ref)
            delta=(write-w).double()
            ref=ref.double()
            def q(x):
                return geo[-1]*((a.double().T@x).square().sum()+(x@b.double()).square().sum())
            value=q(ref)
            excess=q(delta)+(delta-ref).square().sum()-value
            err_len=float(abs(delta.norm()-ref.norm())/prop.double().norm().clamp_min(1.e-25))
            denom=(prop.double().norm()*g.double().norm()).clamp_min(1.e-25)
            err_dot=float(((delta-ref)*g.double()).sum().abs()/denom)
            assert torch.isfinite(s).all() and torch.isfinite(t).all() and int(s[0])==1
            assert float(excess)<=1.e-5*float(value)+1.e-14
            assert max(err_len,err_dot)<cfg["writeback_tol"]
            rows.append(dict(shape=[m,n],case=case,changed=int(s[5]),length=err_len,work=err_dot,
                             excess=float(excess),mass=float(value)))
    assert sum(v["changed"] for v in rows)>=5
    save("results/checks.json",rows)
    print("verified",len(rows),"directions",flush=True)


def read(p):
    return json.loads(p.read_text())


def statefile(idx):
    if idx=="source":
        return second/"artifacts/state-0.pt"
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
            if rule=="turn":
                assert torch.isfinite(opt.sums).all() and torch.isfinite(opt.peaks).all()
                assert (opt.sums[:,0]==b*U).all()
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
                trainable=sum(p.numel() for p in model.parameters()),state_bytes=moments+hist.get("full" if rule=="turn" else rule,0),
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


def schedule(seeds):
    order=[[0,1,"turn","source"],[0,2,"turn",0]]
    for seed in seeds:
        start=len(order)
        order.append([seed,0,"tuned",None])
        rules=list(cfg["rules"])
        rules=rules[seed-1:]+rules[:seed-1]
        for name in rules:
            order.append([seed,1,name,start])
        for name in reversed(rules):
            order.append([seed,2,name,start+1+rules.index(name)])
    return order


def elapsed_budget(order):
    schedule0=read(second/"results/schedule.json")
    assert schedule0["lengths"]==cfg["windows"]
    assert schedule0["seed"]==0 and schedule0["order"][0]==[0,"tuned",None]
    rates=[]
    for i,(_,name,_) in enumerate(schedule0["order"]):
        src=read(second/f"results/run-{i}.json")
        assert src["rule"]==name
        if name in cfg["rules"]:
            rates.append(src["steps"]/src["training_seconds"])
    assert len(rates)==7
    for i in range(len(order)):
        r=read(here/f"results/run-{i}.json")
        rates.append(r["steps"]/r["training_seconds"])
    speed=min(rates)
    rem=remaining()
    capacity=int(speed*max(0.,rem-cfg["cutoff_seconds"])*cfg["training_fraction"])
    return dict(slowest=speed,seconds_left=int(rem),capacity=capacity,
                base_steps=sum(cfg["windows"][1:])*B,per_seed=(cfg["windows"][0]+len(cfg["rules"])*sum(cfg["windows"][1:]))*B)


def execute():
    prescreen=here/"results/entry.json"
    if not prescreen.exists():
        before=elapsed_budget([])
        save("results/entry.json",before)
    else:
        before=read(prescreen)
    print("initial budget",before,flush=True)
    if before["capacity"]<before["base_steps"]:
        print("insufficient for paired experiment",flush=True)
        return
    verify()
    world=World(Dynamics())
    if (here/"results/schedule.json").exists():
        current=read(here/"results/schedule.json")
        assert current["order"]==schedule(current["extra"])
    else:
        current=dict(extra=[],order=schedule([]),lengths=cfg["windows"],budget=before,complete=False)
        save("results/schedule.json",current)
    idx=0
    while True:
        if idx==len(current["order"]):
            if current["complete"]:break
            budget=elapsed_budget(current["order"])
            count=min(len(cfg["seeds"])-1,budget["capacity"]//budget["per_seed"])
            chosen=cfg["seeds"][1:count+1]
            current=dict(extra=chosen,order=schedule(chosen),lengths=cfg["windows"],budget=budget,complete=True)
            save("results/schedule.json",current)
            print("additional seeds",chosen,budget,flush=True)
            if not chosen:break
        seed,stage,rule,parent=current["order"][idx]
        configure(seed)
        dest=here/f"results/run-{idx}.json"
        if dest.exists():
            old=read(dest)
            assert [old["seed"],old["stage"]-1,old["rule"],old["parent"]]==[seed,stage,rule,parent]
        else:
            if seed and stage==0:
                budget=elapsed_budget(current["order"][:idx])
                if budget["capacity"]<budget["per_seed"]:
                    chosen=[s for s in current["extra"] if s<seed]
                    current.update(extra=chosen,order=schedule(chosen),budget_stop=budget)
                    save("results/schedule.json",current)
                    print("insufficient remaining capacity",budget,flush=True)
                    break
            print("branch",idx,"of",len(current["order"]),"seed",seed,"phase",stage+1,flush=True)
            one(world,idx,stage,rule,parent,cfg["windows"])
            gc.collect()
        idx+=1
    print("complete",resources(),flush=True)


stream=torch.cuda.Stream(priority=0)
with torch.cuda.stream(stream),wp.ScopedStream(wp.stream_from_torch(stream)):
    execute()
