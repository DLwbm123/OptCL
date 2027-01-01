"""One paired training trajectory and two evaluation-only parameter averages."""
import copy
import json
import os
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_rates_v378.check import source, out, units, rates, totals, validate, verify


def run(p,i):
    import torch
    from matrix_balanced_v375.response_adam import ResponseAdam
    from matrix_probe_v364.optimizer import gram_error

    assert int(os.environ["DEVICE"])==4 and torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(p["memory_fraction"])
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
    from matrix_domain_transfer_v208.trial import model, Domains, cifar

    job=p["jobs"][i]
    part,kind,order,seed,arm,l=job
    dest=out/f"run-{i}.json"
    assert not dest.exists() and (part=="cal" or (out/"selection.json").exists())
    seq=Domains(part,order if order>=0 else 2)
    if order>=0:
        assert set(seq.names)==set(p["orders"][order])
        seq.names=list(p["orders"][order])
    else:
        assert seq.names==p["mixed_order"]
    net=model(kind,seed)
    assert net.fc.out_features==7
    params=list(net.parameters())
    ids=tuple(map(id,params))
    readers={k:copy.deepcopy(net).requires_grad_(False).eval() for k in (100,300)}
    averages={k:list(reader.parameters()) for k,reader in readers.items()}
    for ps in averages.values():
        assert len(ps)==len(params)
        assert all(y.shape==x.shape and not y.requires_grad for x,y in zip(params,ps,strict=True))
    assert len({q.data_ptr() for q in params+averages[100]+averages[300]})==3*len(params)
    opt=(torch.optim.Adam if arm=="adam" else ResponseAdam)(params,lr=rates[l])
    if arm!="adam":
        assert opt.param_groups[0]["gain"]==p["constant"]
    step_count=0
    gram=0.
    stages=[]

    class Step:
        def zero_grad(self):
            net.zero_grad(set_to_none=False)

        @torch.no_grad()
        def step(self):
            nonlocal step_count
            opt.step()
            step_count+=1
            for k,a in averages.items():
                torch._foreach_lerp_(a,params,1./min(k,step_count))

    step=Step()
    start=cifar.now()
    print("begin",i,flush=True)

    @torch.no_grad()
    def evaluate(reader):
        reader.eval()
        scores=[]
        for pair in seq.tests:
            acc=[]
            for x,y in seq.batches(pair):
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    z=reader(x)
                assert torch.isfinite(z).all()
                acc.append((z.argmax(1)==y).sum())
            scores.append(int(torch.stack(acc).sum()))
        return scores

    @torch.no_grad()
    def record(epoch):
        nonlocal gram
        assert tuple(map(id,net.parameters()))==ids
        assert all(int(opt.state[t]["step"])==step_count for t in params)
        assert torch.stack([torch.isfinite(t).all() for t in params+averages[100]+averages[300]]).all()
        if arm!="adam":
            gram=max(gram,gram_error(opt))
            assert gram<.001 and opt.param_groups[0]["tick"]==step_count
        hits={"raw":evaluate(net)}
        for k,reader in readers.items():
            # Fixed BN buffers are shared in value only. EMA never writes to the training model.
            buffers=list(zip(net.buffers(),reader.buffers(),strict=True))
            if buffers:
                assert torch.stack([(x==y).all() for x,y in buffers]).all()
            hits[f"ema{k}"]=evaluate(reader)
        ns=[len(t[1])for t in seq.tests]
        assert ns==[totals[part][n]for n in seq.names[:len(ns)]]
        stages.append(dict(epoch=epoch,tick=step_count,hits=hits,total=ns,
                           peak=torch.cuda.max_memory_allocated()))
        print("counts",i,step_count,hits["raw"],round(cifar.now()-start,2),flush=True)

    if order>=0:
        for j,name in enumerate(seq.names):
            seq.enter(j)
            assert seq.steps==units[name]
            torch.cuda.reset_peak_memory_stats()
            initial=net.fc.weight.detach().clone()
            for ep in range(p["epochs"]):
                seq.epoch(net,step,j,seed,ep)
            assert not torch.equal(initial,net.fc.weight)
            del initial,seq.current
            seq.tests.append(seq.load(name,part))
            record(15)
    else:
        parts=[seq.load(n,"train")for n in seq.names]
        seq.current=tuple(torch.cat(group) for group in zip(*parts))
        del parts
        assert len(seq.current[1])==6390
        seq.steps=50
        torch.cuda.reset_peak_memory_stats()
        for ep in range(p["epochs"]):
            seq.epoch(net,step,0,seed,ep)
            if ep+1 in (1,5,10,15):
                seq.tests=[]
                seq.tests=[seq.load(n,part) for n in seq.names]
                record(ep+1)
                torch.cuda.reset_peak_memory_stats()
        del seq.current

    r=dict(version=378,device=4,job=job,row=i,lr=rates[l],sequence=seq.names,
           tick=step_count,stages=stages,gram=gram,elapsed=cifar.now()-start)
    tmp=dest.with_suffix(".part")
    tmp.write_text(json.dumps(r,allow_nan=False)+"\n")
    verify(i,tmp,p)
    tmp.replace(dest)
    print("done",i,round(r["elapsed"],2),flush=True)


if __name__=="__main__":
    plan=validate()
    if os.environ.get("JOB")=="run":
        run(plan,int(os.environ["ROW"]))
    else:
        print("planned",len(plan["jobs"]))
