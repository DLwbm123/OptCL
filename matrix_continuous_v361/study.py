"""Run exactly one frozen trajectory, or validate the schedule without importing CUDA."""
import json
import math
import os
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
root = here.parent
out = here / "results"
sys.path.insert(0, str(root))
from matrix_domains_v245.study import read, source

domains = {"art_painting": (11,164), "photo": (9,135), "cartoon": (12,188), "sketch": (20,313)}


def validate():
    if not __debug__:
        raise RuntimeError("Checks must be enabled")
    p = read(here/"plan.json")
    assert p['version']==361 and p['frozen'] and p['development_only']
    assert p['rules']==['none','low','full','matched','boundary','reference']
    assert p['jobs']==[[4,1,3,496733]]*6
    assert p['split']=='decision' and p['epochs']==15 and p['replay_owner'] is None
    assert (p['constant'],p['interval'],p['every'],p['history_rank'])==(.1,20,10,32)
    return p

def run(p,i):
    phase,m,o,seed=job=p['jobs'][i]
    kind,rule=p['models'][m],p['rules'][i]
    device=int(os.environ["DEVICE"])
    dest=out/f"run-{i}.json"
    assert not dest.exists()
    import torch
    assert torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(p["memory_fraction"],0)
    assert str(torch.cuda.get_device_properties(0).uuid).lower() == os.environ["CUDA_VISIBLE_DEVICES"].removeprefix("GPU-").lower()
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    os.chdir(source)
    sys.path.insert(0,str(source))
    from matrix_domain_transfer_v208.trial import Domains,model,cifar
    from matrix_continuous_v361.optimizer import Continuous
    from matrix_continuous_v361.analyze import read_run
    seq=Domains(p['split'],o)
    net=model(kind,seed)
    ids=tuple(map(id,net.parameters()))
    external=rule=='reference'
    if external:
        from matrix_continuous_v361.reference import Reference
        step=Reference(net,kind,seq)
    else:
        opt=Continuous(net.parameters(),rule=rule,lr=p['rate'],k=p['history_rank'],
                       every=p['every'],interval=p['interval'],strength=p['constant'],**p['parameters'])
        class Step:
            def zero_grad(self):
                net.zero_grad(set_to_none=False)
            def step(self):
                opt.step(graph=p['graph'])
        step=Step()

    stages=[]
    start=cifar.now()
    done=0
    print('start',i,device,flush=True)
    for t in range(p['tasks']):
        seq.enter(t)
        assert tuple(map(id,net.parameters()))==ids
        torch.cuda.reset_peak_memory_stats()
        if external:
            net.zero_grad(set_to_none=True)
            step.begin(t)
        initial=net.fc.weight.detach().clone()
        before=cifar.now()
        for ep in range(p['epochs']):
            seq.epoch(net,step,t,seed,ep)
        elapsed=cifar.now()-before
        assert not torch.equal(initial,net.fc.weight)
        del initial,seq.current
        n=seq.steps*p['epochs']
        done+=n
        if external:
            a=step.finish()
            assert a['steps']==n
        else:
            a=opt.audit()
            assert a['tick']==done
            assert a['samples']==(0 if rule=='none' else (done+9)//10)
            assert a['changes']==(t if rule=='boundary' else 0 if rule=='none' else done//20)
            if rule=='boundary' and t==0:assert a['totals']['changed']==0
            if rule=='boundary' and t<3:opt.reset_anchor()
        assert torch.stack([torch.isfinite(v).all() for v in net.parameters()]).all()
        peak=torch.cuda.max_memory_allocated()
        ev=seq.evaluate(net,t)
        stages.append(dict(stage=t+1,loop=elapsed,peak=peak,steps=n,checks=a,**ev))
        print('counts',i,t+1,ev['hits'],ev['total'],round(elapsed,2),flush=True)
    result=dict(row=i,job=job,model=kind,device=device,split=seq.split,order=o,seed=seed,phase=phase,
                rule=rule,sequence=seq.names,parameters=p['parameters'] if not external else None,
                version=p['version'],elapsed=cifar.now()-start,stages=stages,
                filters=opt.stats if not external else [])
    try:
        read_run(p,i,result,[])
        if rule=='boundary':
            base=read(out/'run-0.json')
            assert base['stages'][0]['hits']==stages[0]['hits']
    except Exception:
        dest.with_suffix('.failed').write_text(json.dumps(result))
        raise
    tmp=dest.with_suffix('.part')
    tmp.write_text(json.dumps(result,allow_nan=False)+chr(10))
    tmp.replace(dest)
    print('done',i,round(result['elapsed'],2),flush=True)


if __name__ == "__main__":
    plan = validate()
    if os.getenv("JOB") == "run":
        run(plan,int(os.environ["ROW"]))
    else:
        print(len(plan["jobs"]),"declared runs")
