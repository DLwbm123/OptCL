"""A four-domain, fixed-head transfer check with no training-memory access."""
import json
import os
from pathlib import Path
import sys
import torch

here=Path(__file__).resolve().parent
root=here.parent
previous=root/"transfer_matrix_v169"
sys.path.insert(0,str(root))
from matrix_standalone_v204.trial import Batched,Step,build,cifar
from streams import Domains


class Fixed(Step):
    def __init__(self,net,stage,plan,batches,prior):
        self.model=net
        self.alias=[]
        self.op=Batched(list(net.parameters()),stage,dict(plan,batches=batches),"drift",prior)


def model(kind,seed,device="cuda"):
    net=build(kind,seed,device)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed+27)
        head=torch.nn.Linear(net.fc.in_features,7)
        torch.nn.init.kaiming_uniform_(head.weight,nonlinearity="linear")
        torch.nn.init.zeros_(head.bias)
    net.fc=head.to(device)
    return net


def run():
    plan=json.loads((here/"plan.json").read_text())
    os.chdir(previous)  # Read-only original split and pretraining resources.
    i=int(os.environ["ROW"])
    job=plan["jobs"][i]
    m,p,o,seed=job
    kind=plan["models"][m]
    assert plan["frozen"] and plan["rules"][i]=="drift"
    assert plan["devices"][i]==int(os.environ["DEVICE"])==4
    assert plan["rate"]==.1 and plan["target"]==.0002 and plan["epochs"]==15
    out=here/"results"/f"run-{i}.json"
    assert not out.exists()
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    print("start",i,flush=True)
    seq=Domains(plan["split"],o)
    net=model(kind,seed)
    ids=tuple(map(id,net.parameters()))
    prior=None
    stages=[]
    start=cifar.now()
    for stage in range(4):
        seq.enter(stage)
        assert tuple(map(id,net.parameters()))==ids
        original=net.fc.weight.detach().clone()
        net.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        opt=Fixed(net,stage,plan,seq.steps,prior)
        t=cifar.now()
        for ep in range(plan["epochs"]):
            seq.epoch(net,opt,stage,seed,ep)
        train=cifar.now()-t
        assert not torch.equal(original,net.fc.weight)
        prior,stats=opt.export()
        peak=torch.cuda.max_memory_allocated()
        assert stats["steps"]==seq.steps*15
        del opt,seq.current,original
        net.zero_grad(set_to_none=True)
        ev=seq.evaluate(net,stage)
        stages.append(dict(stage=stage+1,loop=train,peak=peak,nparam=sum(p.numel() for p in net.parameters()),
                           **ev,**stats))
        print("stage",i,stage+1,round(train,2),peak,flush=True)
    result=dict(job=job,model=kind,device=4,split=seq.split,order=o,seed=seed,sequence=seq.names,
                rule="drift",elapsed=cifar.now()-start,stages=stages)
    tmp=out.with_suffix(".part")
    tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
    tmp.replace(out)
    print("done",i,round(result["elapsed"],2),flush=True)


if __name__=="__main__":
    run()
