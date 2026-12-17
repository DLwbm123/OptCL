"""Run one locked matrix rule on current-only CIFAR-100, with no sample memory."""
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import torch
from torch import nn

here=Path(__file__).resolve().parent
root=here.parent
prev=root/"matrix_gradient_profile_v203"
sys.path[:0]=[str(prev),str(root)]
from adapter import Operator
from native import Rule,cubic
from response_optimizer import cifar
from transfer_pilot_v130.classification import Tiny


def build(kind,seed,device="cuda"):
    if kind=="cnn":
        if device=="cpu":
            from torchvision.models import resnet18
            net=resnet18(weights=None)
            net.fc=nn.Linear(net.fc.in_features,100)
            return net
        return cifar.initialize(seed)
    assert kind=="transformer"
    torch.manual_seed(seed)
    return Tiny().to(device)


class Batched(Operator):
    """Use the v203 block kernel verbatim, including rectangular and token tensors."""
    @torch.no_grad()
    def __init__(self,params,stage,plan,mode,history):
        self.model=nn.ParameterList(params)
        self.plan=plan
        self.rate=plan["rate"]
        self.calls=0
        self.graph=None
        self.stage=stage
        groups=defaultdict(list)
        self.vectors=[]
        for p in self.model:
            if p.ndim<=1:
                self.vectors.append(p)
            else:
                groups[tuple(p.shape)].append(p)
        self.groups=list(groups.values())
        x=self.groups[0][0]
        self.vector_rate=-self.rate*cubic(x.new_ones(()))*(.25 if stage else 1.)
        self.total=x.new_zeros(7,dtype=torch.float64)
        self.peak,self.early=self.total.clone(),self.total.clone()
        assert (history is None)==(stage==0)
        previous=[None]*len(self.groups) if history is None else history
        self.rules=[Rule(torch.stack([p.flatten(1) for p in ps]),mode,plan["batches"],q)
                    for ps,q in zip(self.groups,previous,strict=True)]
        self.audit=[self.total.new_zeros(len(ps),len(Rule.columns)) for ps in self.groups]
        self.bound=self.total.new_zeros(2)


class Step:
    def __init__(self,model,stage,plan,mode,prior):
        self.model=model
        self.known=stage*10
        self.alias=[]
        params=[]
        heads=set(model.fc.parameters())
        for p in model.parameters():
            if p in heads:
                # The training protocol freezes the old rows, not the optimizer.
                q=nn.Parameter(p.detach()[self.known:])
                assert q.size(0)==10
                self.alias.append((p,q))
                params.append(q)
            else:
                params.append(p)
        self.op=Batched(params,stage,plan,mode,prior)

    def zero_grad(self):
        self.model.zero_grad(set_to_none=False)

    def step(self):
        for p,q in self.alias:
            q.grad=p.grad[self.known:]
        self.op.step(self.op.rate)

    def export(self):
        stats=self.op.finish()
        out=[block.export(self.op.calls) for block in self.op.rules]
        return out,dict(state=sum(t.nbytes for t in out),matrices=stats["blocks"],steps=stats["steps"],
                        gradient_work=stats["mean"]["gradient_work"],uphill=stats["mean"]["uphill"],
                        violation=stats.get("violation",0.),negative=stats.get("negative",0.))


@torch.no_grad()
def evaluate(net,seq,stage):
    _,z,y=seq.evaluate(net,stage)
    n=stage+1
    assert z.shape==(n*500,n*10) and torch.isfinite(z).all()
    pred=z.argmax(-1)
    confusion=torch.bincount((y//10)*n+pred//10,minlength=n*n).reshape(n,n)
    local=z.reshape(-1,n,10)[torch.arange(len(y),device=y.device),y//10].argmax(-1)
    hit=lambda b:b.view(n,500).sum(1).tolist()
    return dict(seen=hit(pred==y),within=hit(local==y%10),groups=confusion.tolist())


def run():
    plan=json.loads((here/"plan.json").read_text())
    sel=json.loads((prev/"results"/"decision.json").read_text())
    mode=sel["selection"] or "drift"
    job_id=int(os.environ["ROW"])
    job=plan["jobs"][job_id]
    model,pos,order,seed=job
    assert plan["rules"][job_id]=="locked" and plan["frozen"]
    assert int(os.environ["DEVICE"])==plan["devices"][job_id]==4
    kind=plan["models"][model]
    out=here/"results"/f"run-{job_id}.json"
    assert not out.exists()
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    print("start",job_id,flush=True)
    images=cifar.Images("train")
    seq=cifar.Sequence(images,order)
    assert seq.split=="development" and seq.evalset is images
    assert not torch.isin(torch.cat(seq.fit),torch.cat(seq.valid)).any()
    assert seq.steps==36 and plan["epochs"]==15
    net=build(kind,seed)
    history=None
    stages=[]
    start=cifar.now()
    for stage in range(10):
        k=10*stage
        cifar.expand(net,k,seed)
        old=[p[:k].detach().clone() for p in net.fc.parameters()]
        net.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        opt=Step(net,stage,plan,mode,history)
        before=cifar.now()
        for ep in range(plan["epochs"]):
            cifar.epoch(net,opt,seq,stage,seed,ep)
        loop=cifar.now()-before
        assert all(torch.equal(p[:k],q) for p,q in zip(net.fc.parameters(),old,strict=True))
        history,stats=opt.export()
        peak=torch.cuda.max_memory_allocated()
        del opt,old
        net.zero_grad(set_to_none=True)
        stages.append(dict(stage=stage+1,frozen=k,loop=loop,peak=peak,**stats,
                           **evaluate(net,seq,stage)))
        print("stage",job_id,stage+1,round(loop,2),peak,flush=True)
    record=dict(job=job,rule="locked",mode=mode,model=kind,order=order,seed=seed,
                split=seq.split,device=4,classes=seq.classes.tolist(),elapsed=cifar.now()-start,stages=stages)
    tmp=out.with_suffix(".part")
    tmp.write_text(json.dumps(record,allow_nan=False)+"\n")
    tmp.replace(out)
    print("done",job_id,round(record["elapsed"],2),flush=True)


if __name__=="__main__":
    run()
