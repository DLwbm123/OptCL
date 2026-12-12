"""Reproducibility diagnostic on identical training batches. No official test I/O."""
from pathlib import Path
import importlib.util
import os
import sys
import torch

sys.path.insert(0,str(Path.cwd().parent))
from response_optimizer.cifar import (OUT, Images, Sequence, initialize, expand, epoch,
                                      score, capture, record, now)
from response_optimizer.readout import JointReadout
from response_optimizer.upstream import load
SEED = 316100


def operator():
    from interventions.fogo import _kmeans_assign_stats
    g = torch.Generator(device="cuda").manual_seed(11)
    x,c = [torch.randn(n,128,device="cuda",generator=g) for n in (2048,16)]
    answer = {}
    for flag in (False, True):
        torch.use_deterministic_algorithms(flag)
        sums,counts = [],[]
        for _ in range(20):
            m = torch.zeros(len(c),device="cuda")
            s = torch.zeros_like(c)
            _kmeans_assign_stats(x,c,m,s)
            sums.append(s)
            counts.append(m)
        answer[str(flag)] = dict(counts=all(torch.equal(v,counts[0]) for v in counts),
                                 distinct=sum(not torch.equal(v,sums[0]) for v in sums),
                                 maximum=max(float((v-sums[0]).abs().max()) for v in sums))
    torch.use_deterministic_algorithms(False)
    return answer


def tensors(x):
    if torch.is_tensor(x):
        yield x.detach().cpu().clone()
    elif isinstance(x,dict):
        for k,v in sorted(x.items(),key=lambda pair:str(pair[0])):
            yield from tensors(v)
    elif isinstance(x,(tuple,list)):
        for v in x:
            yield from tensors(v)
    elif type(x).__module__.startswith("interventions"):
        yield from tensors(vars(x))


def compare(a,b):
    assert len(a)==len(b)>0
    for x,y in zip(a,b):
        assert (x.shape,x.dtype)==(y.shape,y.dtype)
    return dict(total=len(a),distinct=sum(not torch.equal(x,y) for x,y in zip(a,b)),
                maximum=max(float((x.double()-y.double()).abs().max()) for x,y in zip(a,b) if x.numel()))


def run(fixed,short=False,historical=False):
    ref = load(deterministic=fixed)
    model = legacy.base.model_init() if historical else initialize(SEED)
    book = None
    matrix = []
    head = JointReadout(512,100,"cuda")
    snapshots = []
    for g in range(1 if short else 2):
        t = now()
        if historical:
            legacy.expand(model,10*g)
        else:
            expand(model,10*g,SEED)
        opt = ref(model,g,"fogo",book)
        for ep in range(1 if short else 15):
            if historical:
                assert legacy.epoch(model,opt,old,g,lut,g*10,ep)["steps"]==36
            else:
                epoch(model,opt,seq,g,SEED,ep)
        if short:
            book = opt.opt.codebook_state_dict()
        else:
            book = opt.end()
        snapshots.append((list(tensors(model.state_dict())),list(tensors(book))))
        if not short:
            if historical:
                parts = []
                for i in range(g+1):
                    model.eval()
                    with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
                        parts.append(torch.cat([model(x).float() for x,_ in old.batches(old.decision[i])]))
                y = lut[old.y[torch.cat(old.decision[:g+1])]]
                raw = torch.cat(parts)
            else:
                x,_ = capture(model,seq.train,seq.fit[g])
                head.observe(x,seq.lut[seq.train.y[seq.fit[g]]],10*(g+1))
                x,raw,y = seq.evaluate(model,g)
                assert torch.isfinite(head(x)).all()
            matrix.append(score(raw,y))
        print("progress",short,fixed,historical,g+1,round(now()-t,2),flush=True)
    return snapshots,matrix


def differences(a,b):
    return [dict(model=compare(x[0],y[0]),book=compare(x[1],y[1])) for x,y in zip(a,b)]


def check(rows):
    assert all(r[k]["distinct"]==0 for r in rows for k in ("model","book"))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    load()
    spec = importlib.util.spec_from_file_location("legacy",OUT.parent/"cifar100_pycil_v23/run.py")
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    os.chdir(OUT)
    old = legacy.base.Images(tasks=10)
    seq = Sequence(Images("train"),42)
    lut = legacy.mapping(old,range(10))
    assert torch.equal(lut,seq.lut) and torch.equal(seq.train.x,old.x)
    assert all(torch.equal(old.train[i],seq.fit[i]) and torch.equal(old.decision[i],seq.valid[i]) for i in range(10))
    out = dict(operator=operator())
    record("repeat.json",out)
    for flag in (False,True):
        a,_ = run(flag,short=True)
        b,_ = run(flag,short=True)
        out["repeat_"+str(flag)] = differences(a,b)
        record("repeat.json",out)
    check(out["repeat_True"])
    a,ma = run(True,historical=True)
    b,mb = run(True)
    out.update(paths=differences(a,b),old=ma,current=mb)
    record("repeat.json",out)
    check(out["paths"])
    assert ma==mb
    print("paired check passed",flush=True)
