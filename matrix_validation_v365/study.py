"""A single predeclared PACS development trajectory with no optimizer boundary input."""
import json
import os
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_domains_v245.study import source

order2=["art_painting","photo","cartoon","sketch"]
units=dict(zip(order2,[11,9,12,20]))
counts=dict(zip(order2,[164,135,188,313]))


def validate():
    plan=json.loads((here/"plan.json").read_text())
    assert __debug__ and plan["frozen"] and plan["version"]==365
    assert plan["split"]=="decision" and plan["epochs"]==15
    assert plan["batch_size"]==128 and plan["resolution"]==96
    assert plan["lr_adam"]==5e-5 and plan["lr_matrix"]==.1
    assert len(set(plan["seeds"]))==5
    targets=set()
    for model,orders,rules in [
        ("transformer",[2,3],["window","reset","none","adam","fresh1","carry01"]),
        ("transformer",[0],["window","weak","none","adam"]),
        ("cnn",[2,3],["window","reset","none","adam"])]:
        targets.update((model,o,s,r) for s in plan["seeds"] for o in orders for r in rules)
    assert len(plan["jobs"])==120 and targets==set(map(tuple,plan["jobs"]))
    return plan


def run(plan,index):
    import torch
    from torch.nn import functional as F
    from matrix_probe_v364.optimizer import gram_error
    from matrix_window_v363.timing import state_bytes
    from matrix_validation_v365.controls import make
    assert torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(plan["memory_fraction"])
    uid=str(torch.cuda.get_device_properties(0).uuid).lower()
    assert uid==os.environ["CUDA_VISIBLE_DEVICES"].removeprefix("GPU-").lower()
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    os.chdir(source)
    sys.path.insert(0,str(source))
    from matrix_domain_transfer_v208.trial import model,Domains,cifar
    job=plan["jobs"][index]
    kind,order,seed,rule=job
    dest=here/"results"/f"run-{index}.json"
    assert not dest.exists()
    seq=Domains(plan["split"],order or 2)
    assert seq.names==(order2[::-1] if order==3 else order2)
    net=model(kind,seed)
    assert net.fc.out_features==7
    ids=tuple(map(id,net.parameters()))
    opt=make(net.parameters(),rule,plan)
    legacy=rule in ("carry01","fresh1")
    gram=[]
    steps=0

    class Step:
        def zero_grad(self):
            net.zero_grad(set_to_none=False)

        def step(self):
            nonlocal steps
            if legacy:
                opt.step(graph=True)
            else:
                opt.step()
            steps+=1
            if rule!="adam" and not legacy and steps%20==0:
                err=gram_error(opt)
                assert err<1e-3,err
                gram.append(err)

    step=Step()
    stages=[]
    start=cifar.now()
    print("begin",index,flush=True)

    def record(ep,ev):
        assert tuple(map(id,net.parameters()))==ids
        assert torch.stack([torch.isfinite(v).all() for v in net.parameters()]).all()
        if legacy:
            checks=opt.audit()
            assert checks["tick"]==steps and checks["changes"]==steps//20
            assert checks["samples"]==(steps+9)//10
        elif rule=="adam":
            assert all(int(opt.state[v]["step"])==steps for v in net.parameters())
        else:
            assert opt.param_groups[0]["tick"]==steps
        assert ev["total"]==[counts[n] for n in seq.names[:len(ev["hits"])]]
        assert all(0<=a<=b for a,b in zip(ev["hits"],ev["total"]))
        stages.append(dict(epoch=ep,tick=steps,peak=torch.cuda.max_memory_allocated(),
                           state=state_bytes(opt),**ev))
        print("counts",index,steps,ev["hits"],round(cifar.now()-start,2),flush=True)

    if order:
        for j,name in enumerate(seq.names):
            seq.enter(j)
            assert seq.steps==units[name]
            torch.cuda.reset_peak_memory_stats()
            initial=net.fc.weight.detach().clone()
            for ep in range(plan["epochs"]):
                seq.epoch(net,step,j,seed,ep)
            assert not torch.equal(initial,net.fc.weight)
            del initial,seq.current
            record(15,seq.evaluate(net,j))
        assert steps==780
    else:
        # One shuffle of the complete population per epoch, no domain labels.
        parts=[seq.load(n,"train") for n in seq.names]
        seq.current=tuple(torch.cat(group) for group in zip(*parts))
        del parts
        assert len(seq.current[1])==6390
        seq.steps=50
        torch.cuda.reset_peak_memory_stats()
        for ep in range(plan["epochs"]):
            seq.epoch(net,step,0,seed,ep)
            if ep+1 in (1,5,10,15):
                seq.tests=[]
                for j in range(4):
                    ev=seq.evaluate(net,j)
                record(ep+1,ev)
                torch.cuda.reset_peak_memory_stats()
        del seq.current
        assert steps==750

    result=dict(version=365,device=int(os.environ["DEVICE"]),row=index,job=job,
                split=seq.split,sequence=seq.names,stages=stages,tick=steps,
                elapsed=cifar.now()-start,max_gram=max(gram,default=0.))
    tmp=dest.with_suffix(".part")
    tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
    tmp.replace(dest)
    print("done",index,round(result["elapsed"],2),flush=True)


if __name__=="__main__":
    p=validate()
    if os.environ.get("JOB")=="run":
        run(p,int(os.environ["ROW"]))
    else:
        print("planned",len(p["jobs"]))
