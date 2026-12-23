"""Fixed seven-class stream with unused training seeds and paired policies."""
import json
import os
from pathlib import Path
import sys
here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root))
from matrix_domains_v245.study import read,source
from matrix_domain_directions_v333.optimizer import DirectionMetric


def validate():
    plan=read(here/"plan.json")
    ref=read(root/"matrix_domain_context_v267"/"plan.json")
    for key in ("split","phase","resolution","models","replay_owner","source",
                "epochs","tasks","rate","batch_size","graph"):
        assert plan[key]==ref[key]
    assert plan["parameters"]==ref["parameters"][0]
    assert plan["frozen"] and plan["development_only"] and __debug__
    assert plan["seeds"]==list(range(496361,496367)) and plan["orders"]==[2,3]
    assert plan["controls"]==list(DirectionMetric.policies)
    jobs=[([4,m,o,s],rule) for s in plan["seeds"] for o in plan["orders"]
          for m in range(2) for rule in plan["controls"]]
    assert list(zip(plan["jobs"],plan["rules"],strict=True))==jobs
    assert plan["devices"]==[7]*len(jobs)
    return plan


def run(plan,i):
    import torch
    os.chdir(source)
    from matrix_domain_transfer_v208.trial import Domains,model,cifar
    assert torch.cuda.device_count()==1 and int(os.environ["DEVICE"])==7
    assert str(torch.cuda.get_device_properties(0).uuid).lower()==os.environ["CUDA_VISIBLE_DEVICES"].removeprefix("GPU-").lower()
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    phase,m,o,seed=job=plan["jobs"][i]
    rule=plan["rules"][i]
    kind=plan["models"][m]
    destination=here/"results"/f"run-{i}.json"
    if destination.exists():
        raise FileExistsError(destination)
    seq=Domains(plan["split"],o)
    net=model(kind,seed)
    ids=tuple(map(id,net.parameters()))
    opt=DirectionMetric(net.parameters(),lr=plan["rate"],rule=rule,seed=seed,**plan["parameters"])
    class Step:
        def zero_grad(self):
            net.zero_grad(set_to_none=False)
        def step(self):
            opt.step(graph=plan["graph"])
    step=Step()
    stages=[]
    start=cifar.now()
    print("start",i,7,flush=True)
    for t in range(4):
        seq.enter(t)
        assert tuple(map(id,net.parameters()))==ids
        net.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        initial=net.fc.weight.detach().clone()
        before=cifar.now()
        for ep in range(plan["epochs"]):
            seq.epoch(net,step,t,seed,ep)
        elapsed=cifar.now()-before
        assert not torch.equal(initial,net.fc.weight)
        del initial,seq.current
        stats=opt.finish_task()
        assert stats["steps"]==stats["min_steps"]==seq.steps*15
        assert stats["totals"]["history"]==(stats["blocks"]*stats["steps"] if t else 0)
        assert ("direction" in stats)==bool(t)
        assert not t or not stats.get("dual",[])
        peak=torch.cuda.max_memory_allocated()
        net.zero_grad(set_to_none=True)
        ev=seq.evaluate(net,t)
        if not t and i%4:
            base=read(destination.parent/f"run-{i-i%4}.json")
            assert base["job"]==job and base["rule"]=="true"
            first=base["stages"][0]
            assert all(first[k]==v for k,v in ev.items())
            assert first["checks"]["prior_stats"]==stats["prior_stats"]
        stages.append(dict(stage=t+1,loop=elapsed,peak=peak,steps=stats["steps"],
                           nparam=sum(p.numel() for p in net.parameters()),
                           state=stats["history_bytes"],checks=stats,**ev))
        print("counts",i,t+1,ev["hits"],ev["total"],round(elapsed,2),flush=True)
    result=dict(job=job,model=kind,device=7,split=seq.split,order=o,seed=seed,phase=phase,
                rule=rule,sequence=seq.names,parameters=plan["parameters"],version=plan["version"],
                elapsed=cifar.now()-start,stages=stages)
    tmp=destination.with_suffix(".part")
    tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
    tmp.replace(destination)
    print("done",i,round(result["elapsed"],2),flush=True)


if __name__=="__main__":
    p=validate()
    if os.getenv("JOB")=="run":
        run(p,int(os.environ["ROW"]))
    else:
        print(len(p["jobs"]),"declared runs")
