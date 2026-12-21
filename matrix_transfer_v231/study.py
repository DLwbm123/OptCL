"""Unchanged v217 current-task training, with only the optimizer replaced."""
import os
import json
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parent
sys.path.insert(0,str(root))


def read(file):
    return json.loads(file.read_text())


def validate(directory):
    plan = read(directory/"plan.json")
    ref = read(root/"matrix_direction_attribution_v217"/"plan.json")
    assert __debug__ and plan["frozen"] and plan["development_only"] and plan["reference"]==217
    assert all(plan[k]==ref[k] for k in ("models","source","rate","epochs","replay_owner"))
    assert plan["replay_owner"] is None and plan["split"]=="development"
    assert [plan[k] for k in ("resolution","tasks","epochs","batches","batch_size",
                               "train_per_class","heldout_per_class")]==[96,10,15,36,128,450,50]
    assert plan["pairs"][:2]==ref["pairs"]
    assert len(plan["rules"])==len(plan["jobs"])==len(plan["parameters"])==len(plan["devices"])
    for index,(v,m,j,order,seed) in enumerate(plan["jobs"]):
        assert v==plan["version"] and m in (0,1) and [order,seed]==plan["pairs"][j]
        assert plan["devices"][index]==7
    return plan


def run(directory,i,optimizer):
    plan = validate(directory)
    assert plan["devices"][i]==int(os.environ["DEVICE"])==7
    version,m,j,order,seed = job = plan["jobs"][i]
    kind = plan["models"][m]
    params = plan["parameters"][i]
    dst = directory/"results"/f"run-{i}.json"
    if dst.exists():
        raise FileExistsError(dst)
    os.chdir(root/"transfer_matrix_v169")
    import torch
    from torch import nn
    from matrix_standalone_v204.trial import build, cifar, evaluate
    assert torch.cuda.device_count()==1
    assert str(torch.cuda.get_device_properties(0).uuid).lower()==os.environ["CUDA_VISIBLE_DEVICES"].removeprefix("GPU-").lower()
    assert (cifar.OUT/"data"/"train").samefile("data/train")
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    print("start",i,7,flush=True)
    images = cifar.Images("train")
    seq = cifar.Sequence(images,order)
    assert seq.evalset is images and not torch.isin(torch.cat(seq.fit),torch.cat(seq.valid)).any()
    assert seq.split==plan["split"] and seq.steps==plan["batches"]
    net = build(kind,seed)
    stages = []
    keep = {}
    start = cifar.now()

    class Adapter:
        # The trainer owns the growing classifier. Old rows are not optimizer parameters.
        def __init__(self,k,carried):
            self.known = k
            self.alias = []
            active = []
            head = set(net.fc.parameters())
            for p in net.parameters():
                if p in head:
                    q = nn.Parameter(p.detach()[k:])
                    assert q.size(0)==10
                    self.alias.append((p,q))
                    active.append(q)
                else:
                    active.append(p)
            self.op = optimizer(active,lr=plan["rate"],**params)
            if k:
                assert set(carried)==set(net.parameters())-head
                for p,state in carried.items():
                    self.op.state[p] = state
            self.calls = 0

        def zero_grad(self):
            net.zero_grad(set_to_none=False)

        def step(self):
            for p,q in self.alias:
                q.grad = p.grad[self.known:]
            self.op.step(graph=plan["graph"])
            self.calls += 1

        def close(self):
            data = self.op.finish_task()
            assert data["min_steps"]==data["steps"]==self.calls==540
            retained = {p:self.op.state[p] for p in set(net.parameters())-set(net.fc.parameters())}
            size = sum(q.nbytes for state in retained.values() for q in state.values() if isinstance(q,torch.Tensor))
            assert size <= data["history_bytes"]
            return retained,size,data

    for t in range(plan["tasks"]):
        k = t*10
        cifar.expand(net,k,seed)
        saved = [p.detach().clone() for p in net.fc.parameters()]
        net.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        opt = Adapter(k,keep)
        before = cifar.now()
        for epoch in range(plan["epochs"]):
            cifar.epoch(net,opt,seq,t,seed,epoch)
        elapsed = cifar.now()-before
        assert all(torch.equal(a[:k],p[:k]) for a,p in zip(saved,net.fc.parameters(),strict=True))
        assert not torch.equal(saved[0][k:],net.fc.weight[k:])
        keep,size,stats = opt.close()
        peak = torch.cuda.max_memory_allocated()
        del opt,saved
        net.zero_grad(set_to_none=True)
        ev = evaluate(net,seq,t)
        ev["hits"] = ev.pop("seen")
        ev["total"] = [500]*(t+1)
        prev = plan.get("first_task_pair",{}).get(str(i))
        if t==0 and prev is not None:
            ref = read(dst.parent/f"run-{prev}.json")
            assert job==ref["job"] and all(ev[key]==ref["stages"][0][key] for key in ev)
        stages.append(dict(stage=t+1,loop=elapsed,peak=peak,frozen=k,nparam=sum(p.numel() for p in net.parameters()),
                           checks=stats,state=size,steps=stats["steps"],**ev))
        print("counts",i,t+1,ev["hits"],ev["within"],round(elapsed,2),flush=True)
    obj = dict(job=job,model=kind,device=7,split=seq.split,order=order,seed=seed,sequence=seq.classes.tolist(),
               rule=plan["rules"][i],parameters=params,phase=version,elapsed=cifar.now()-start,stages=stages)
    tmp = dst.with_suffix(".part")
    tmp.write_text(json.dumps(obj,allow_nan=False)+"\n")
    tmp.replace(dst)
    print("done",i,round(obj["elapsed"],2),flush=True)


if __name__=="__main__":
    if os.getenv("JOB")=="run":
        from matrix_split_v230.optimizer import SplitMetric
        run(here,int(os.environ["ROW"]),SplitMetric)
    else:
        print(len(validate(here)["jobs"]), "declared runs")
