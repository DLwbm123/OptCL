"""Fixed signed-metric rule paired to archived FOGO on two rehearsal-free tasks."""
import os
from pathlib import Path
import json
import torch
from torch import nn
from batcher import root,Grouped
from matrix_domain_transfer_v208.trial import model as make_fixed,Domains
from matrix_standalone_v204.trial import build,Step,cifar,evaluate

here=Path(__file__).resolve().parent
source=root/"transfer_matrix_v169"


class Trainer(Step):
    def __init__(self,net,stage,plan,mode,book,rows,batches):
        self.model=net
        self.alias=[]
        params=[]
        head=set(net.fc.parameters()) if rows is not None else set()
        for p in net.parameters():
            if p in head:
                # Active class entries are newly allocated slices of the expanded head.
                q=nn.Parameter(p.detach()[rows:])
                assert q.size(0)==10
                self.alias.append((p,q))
                params.append(q)
            else:
                params.append(p)
        self.known=rows
        self.op=Grouped(params,stage,plan,mode,batches,book)

    def export(self):
        return self.op.close()


def run():
    plan=json.loads((here/"plan.json").read_text())
    os.chdir(source)
    i=int(os.environ["ROW"])
    job=plan["jobs"][i]
    phase,m,j,o,seed=job
    fixed=phase==4
    mode=plan["rules"][i]
    kind=plan["models"][m]
    assert phase in (4,5) and json.loads(Path(f"phase{phase}.json").read_text())["pairs"][j]==[o,seed]
    assert plan["devices"][i]==int(os.environ["DEVICE"])==4 and plan["frozen"]
    assert plan["rate"]==.1 and plan["target"]==.0002 and plan["epochs"]==15
    assert mode=="full" or (mode=="length" and j in (0,3))
    out=here/"results"/f"run-{i}.json"
    assert not out.exists()
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    print("start",i,flush=True)
    if fixed:
        seq=Domains("decision",o)
        net=make_fixed(kind,seed)
        stable=tuple(map(id,net.parameters()))
        sequence=seq.names
    else:
        images=cifar.Images("train")
        seq=cifar.Sequence(images,o)
        assert seq.evalset is images and not torch.isin(torch.cat(seq.fit),torch.cat(seq.valid)).any()
        assert seq.steps==36
        net=build(kind,seed)
        sequence=seq.classes.tolist()
    assert seq.split==plan["split_by_phase"][str(phase)]
    bank={}
    stages=[]
    start=cifar.now()
    for stage in range(4 if fixed else 10):
        if fixed:
            seq.enter(stage)
            assert tuple(map(id,net.parameters()))==stable
            k=0
        else:
            k=10*stage
            cifar.expand(net,k,seed)
        saved=[p.detach().clone() for p in net.fc.parameters()]
        net.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        opt=Trainer(net,stage,plan,mode,bank,None if fixed else k,seq.steps)
        before=cifar.now()
        for ep in range(plan["epochs"]):
            if fixed:
                seq.epoch(net,opt,stage,seed,ep)
            else:
                cifar.epoch(net,opt,seq,stage,seed,ep)
        elapsed=cifar.now()-before
        assert all(torch.equal(a[:k],p[:k]) for a,p in zip(saved,net.fc.parameters(),strict=True))
        assert not torch.equal(saved[0][k:],net.fc.weight[k:])
        bank,stats=opt.export()
        peak=torch.cuda.max_memory_allocated()
        assert stats["steps"]==seq.steps*15
        assert stats["carried"]==(stats["matrices"]-int(not fixed) if stage else 0)
        del opt,saved
        net.zero_grad(set_to_none=True)
        if fixed:
            del seq.current
            ev=seq.evaluate(net,stage)
        else:
            ev=evaluate(net,seq,stage)
            ev["hits"]=ev.pop("seen")
            ev["total"]=[500]*(stage+1)
        stages.append(dict(stage=stage+1,loop=elapsed,peak=peak,frozen=k,nparam=sum(p.numel() for p in net.parameters()),
                           **ev,**stats))
        print("stage",i,stage+1,round(elapsed,2),peak,flush=True)
    result=dict(job=job,model=kind,device=4,split=seq.split,order=o,seed=seed,sequence=sequence,
                rule=mode,phase=phase,elapsed=cifar.now()-start,stages=stages)
    tmp=out.with_suffix(".part")
    tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
    tmp.replace(out)
    print("done",i,round(result["elapsed"],2),flush=True)


if __name__=="__main__":
    run()
