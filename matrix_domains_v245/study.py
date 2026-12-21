"""Reuse the four-domain image stream and fixed seven-output networks."""
import os
import sys
import json
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parent
source = root/"transfer_matrix_v169"
sys.path.insert(0,str(root))


def read(f):
    return json.loads(f.read_text())


def validate(directory):
    plan = read(directory/"plan.json")
    ref = read(root/"matrix_dual_transfer_v210"/"plan.json")
    assert __debug__ and plan["frozen"] and plan["development_only"]
    assert plan["phase"]==4 and plan["split"]=="decision" and plan["replay_owner"] is None
    assert plan["pairs"]==read(source/"phase4.json")["pairs"]
    assert [plan[k] for k in ("resolution","epochs","tasks","rate","batch_size")]==[96,15,4,.1,128]
    assert all(plan[k]==ref[k] for k in ("source","models","rate","epochs"))
    for i,job in enumerate(plan["jobs"]):
        assert job==ref["jobs"][2*job[2]+job[1]] and plan["devices"][i]==7
    assert len(plan["jobs"])==len(plan["parameters"])==len(plan["rules"])==len(plan["devices"])
    return plan


def run(directory,i,optimizer):
    plan = validate(directory)
    phase,m,j,order,seed = job = plan["jobs"][i]
    kind = plan["models"][m]
    assert int(os.environ["DEVICE"])==plan["devices"][i]==7
    dst = directory/"results"/f"run-{i}.json"
    if dst.exists():
        raise FileExistsError(dst)
    os.chdir(source)
    import torch
    from matrix_domain_transfer_v208.trial import Domains,model,cifar
    assert torch.cuda.device_count()==1
    assert str(torch.cuda.get_device_properties(0).uuid).lower()==os.environ["CUDA_VISIBLE_DEVICES"].removeprefix("GPU-").lower()
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    seq = Domains(plan["split"],order)
    net = model(kind,seed)
    ids = tuple(map(id,net.parameters()))
    params = plan["parameters"][i]
    opt = optimizer(net.parameters(),lr=plan["rate"],**params)

    class Step:
        def zero_grad(self):
            net.zero_grad(set_to_none=False)
        def step(self):
            opt.step(graph=plan["graph"])

    step = Step()
    stages = []
    start = cifar.now()
    print("start",i,7,flush=True)
    for t in range(4):
        seq.enter(t)
        assert tuple(map(id,net.parameters()))==ids
        net.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        initial = net.fc.weight.detach().clone()
        before = cifar.now()
        for ep in range(plan["epochs"]):
            seq.epoch(net,step,t,seed,ep)
        elapsed = cifar.now()-before
        assert not torch.equal(initial,net.fc.weight)
        del initial,seq.current
        stats = opt.finish_task()
        assert stats["steps"]==stats["min_steps"]==seq.steps*15
        assert stats["totals"]["history"]==(stats["blocks"]*stats["steps"] if t else 0)
        peak = torch.cuda.max_memory_allocated()
        net.zero_grad(set_to_none=True)
        ev = seq.evaluate(net,t)
        other = plan.get("first_task_pair",{}).get(str(i))
        if t==0 and other is not None:
            first = read(dst.parent/f"run-{other}.json")
            assert first["job"]==job and all(first["stages"][0][k]==v for k,v in ev.items())
        stages.append(dict(stage=t+1,loop=elapsed,peak=peak,steps=stats["steps"],
                           nparam=sum(p.numel() for p in net.parameters()),state=stats["history_bytes"],
                           checks=stats,**ev))
        print("counts",i,t+1,ev["hits"],ev["total"],round(elapsed,2),flush=True)
    obj = dict(job=job,model=kind,device=7,split=seq.split,order=order,seed=seed,phase=phase,
               rule=plan["rules"][i],sequence=seq.names,parameters=params,version=plan["version"],
               elapsed=cifar.now()-start,stages=stages)
    tmp = dst.with_suffix(".part")
    tmp.write_text(json.dumps(obj,allow_nan=False)+"\n")
    tmp.replace(dst)
    print("done",i,round(obj["elapsed"],2),flush=True)


if __name__=="__main__":
    if os.getenv("JOB")=="run":
        from matrix_pool_v236.optimizer import PooledMetric
        run(here,int(os.environ["ROW"]),PooledMetric)
    else:
        print(len(validate(here)["jobs"]),"declared runs")
