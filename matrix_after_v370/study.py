"""Matched photos and the uncompressed reference control on existing training files."""
import itertools
import json
import os
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_domains_v245.study import source
from matrix_validation_v365.study import order2,units,counts

orders={2:order2,3:order2[::-1],4:["cartoon","art_painting","photo","sketch"],
        5:["cartoon","photo","art_painting"],6:["cartoon","photo","sketch"]}


def validate():
    p=json.loads((here/"plan.json").read_text())
    assert __debug__ and p["frozen"] and p["version"]==370
    assert p["split"]=="decision" and p["epochs"]==15
    assert p["batch_size"]==128 and p["resolution"]==96 and p["lr_matrix"]==.1
    assert p["seeds"]==[520307,520313,520339,520361,520369]
    assert p["legacy_seeds"]==json.loads((here.parent/"matrix_validation_v365/plan.json").read_text())["seeds"]
    all_jobs={("transformer",o,s,"fresh_reset")for o in (2,3)for s in p["legacy_seeds"]}
    all_jobs.update((m,o,s,a) for m in ("transformer","cnn") for o in (3,4,5,6)
                    for s in p["seeds"] for a in ("window","stop" if o>=5 else "none"))
    assert len(p["jobs"])==90 and all_jobs==set(map(tuple,p["jobs"]))
    return p


def run(plan,index):
    import torch
    from matrix_probe_v364.optimizer import gram_error
    from matrix_window_v363.timing import state_bytes
    from matrix_after_v370.optimizer import make,turn_off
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
    seq=Domains(plan["split"],2)
    seq.names=orders[order]
    net=model(kind,seed)
    assert net.fc.out_features==7
    params=list(net.parameters())
    ids=tuple(map(id,params))
    head=set(map(id,net.fc.parameters()))
    opt=make(params,rule,plan)
    legacy=rule=="fresh_reset"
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
            if not legacy and steps%20==0:
                err=gram_error(opt)
                assert err<1e-3,err
                gram.append(err)

    step=Step()
    stages=[]
    start=cifar.now()
    print("begin",index,flush=True)

    @torch.no_grad()
    def snapshot():
        return [p.clone() for p in params]

    @torch.no_grad()
    def motion(pre,mid):
        result={}
        parts=[]
        for p,b,c in zip(params,pre,mid,strict=True):
            x,y=(c-b).double(),(p-c).double()
            parts.append(torch.stack([(x*y).sum(),x.square().sum(),y.square().sum()]))
        for k,flag in (("all",None),("body",False),("head",True)):
            a=torch.stack([v for v,q in zip(parts,ids,strict=True) if flag is None or (q in head)==flag]).sum(0)
            assert (a[1:]>0).all()
            result[k]=(a[0]/a[1:].prod().sqrt()).item()
        return result

    def record(ep,ev):
        assert tuple(map(id,net.parameters()))==ids
        assert torch.stack([torch.isfinite(v).all() for v in net.parameters()]).all()
        if legacy:
            checks=opt.audit()
            assert checks["tick"]==steps and checks["changes"]==steps//20
            assert checks["samples"]==(steps+9)//10
            gram.append(max(row["gram_error"]for row in opt.stats))
        else:
            assert opt.param_groups[0]["tick"]==steps
        assert ev["total"]==[counts[n] for n in seq.names[:len(ev["hits"])]]
        assert all(0<=a<=b for a,b in zip(ev["hits"],ev["total"]))
        stages.append(dict(epoch=ep,tick=steps,peak=torch.cuda.max_memory_allocated(),
                           state=state_bytes(opt),**ev))
        print("counts",index,steps,ev["hits"],round(cifar.now()-start,2),flush=True)

    probe={}
    for j,name in enumerate(seq.names):
        if not legacy and name=="photo":
            pre=snapshot()
        if j==2 and rule=="stop":
            assert steps==315 and order in (5,6)
            turn_off(opt)
        seq.enter(j)
        assert seq.steps==units[name]
        torch.cuda.reset_peak_memory_stats()
        initial=net.fc.weight.detach().clone()
        partial=order==6 and j==2
        for ep in range(8 if partial else plan["epochs"]):
            seq.epoch(net,step,j,seed,ep)
        if partial:
            batches=seq.batches
            seq.batches=lambda *a,**kw:itertools.islice(batches(*a,**kw),5)
            seq.steps=5
            seq.epoch(net,step,j,seed,8)
            seq.batches=batches
            seq.steps=units[name]
        assert not torch.equal(initial,net.fc.weight)
        del initial,seq.current
        record(8.25 if partial else 15,seq.evaluate(net,j))
        if not legacy and name=="photo":
            mid=snapshot()
            probe["prefix"]=[sum(x.double().sum()for x in mid).item(),
                            sum(x.double().square().sum()for x in mid).item()]
    if not legacy:
        probe["cos"]=motion(pre,mid)
        if rule=="stop":
            assert all(not torch.count_nonzero(opt.state[ps[0]]["reduction"])for ps,_ in opt.layout)
    assert steps==(480 if order>=5 else 780)
    result=dict(version=370,device=int(os.environ["DEVICE"]),row=index,job=job,
                split=seq.split,sequence=seq.names,stages=stages,tick=steps,probe=probe,
                elapsed=cifar.now()-start,max_gram=max(gram))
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
