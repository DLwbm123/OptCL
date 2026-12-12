from pathlib import Path
import sys
import json
import math

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path.cwd().parent))
from response_optimizer.cifar import (Images, Sequence, initialize, expand, now, epoch, capture,
                                      score, metrics, strict, OUT, record)
from response_optimizer.blocks import BlockStep
from response_optimizer.step import contrast, transfer
from response_optimizer.qp import allocate
from response_optimizer.readout import JointReadout
from response_optimizer.engine import numerical_bytes


def sample(train, ids, g):
    y = train.y[ids]
    gen = torch.Generator(device="cuda").manual_seed(713000+g)
    picked = []
    for c in torch.unique(y,sorted=True):
        pool = torch.where(y==c)[0]
        perm = torch.randperm(len(pool),device="cuda",generator=gen)
        picked.append(pool[perm[:52]])
    idx = torch.cat(picked).sort().values
    assert len(idx)==520 and len(idx.unique())==520
    return idx


def old_effect(delta, fc):
    s = delta @ fc[:-10].T
    return contrast(s.reshape(*s.shape[:-1],-1,10)).double()


def bounds(ctl, points, a, actual):
    rows = torch.stack([r-l for l,r in zip(points,points[1:])])
    model = ctl.model
    fc = model.fc.weight
    m = len(fc)//10-1
    n = len(ctl.x)
    if not m:
        return {}
    coeff = torch.as_tensor(a,device=rows.device,dtype=torch.double)
    d = contrast(rows@fc[-10:].T).double()
    center = d.sum(0)
    center = center-center.mean(0)
    fit = ctl.design @ torch.cholesky_solve(ctl.design.T@center,ctl.factor)
    r = (center-fit).norm()
    now_norm = (coeff[:,None,None]*d).sum(0).norm()
    predicted = (coeff[:,None,None,None]*old_effect(rows,fc)).sum(0)
    old_norm = predicted.norm()/math.sqrt(m)
    true = old_effect(actual-ctl.x,fc)
    gap = (true-predicted).norm()/math.sqrt(m)
    true_norm = true.norm()/math.sqrt(m)
    disk = ((now_norm-.5*r)**2+old_norm**2)/(.25*r*r).clamp_min(1.e-18)
    assert disk<=1.00001 and true_norm<=.50001*r+gap+1.e-8
    vec = torch.stack([r,now_norm,old_norm,gap,true_norm])/math.sqrt(n)
    return dict(zip(("radius_twice","new","old","nonlinear","actual","disk"),
                    torch.cat([vec,disk.view(1)]).tolist()))


@torch.no_grad()
def commit(ctl, panel, idx):
    model = ctl.model
    candidate, logits = panel()
    points = ctl.proposal(candidate if idx is None else candidate[idx])
    with strict():
        a, _, info = allocate(points,model.fc.weight,ctl,"memory")
        for p, p0, j in ctl.anchor:
            p.lerp_(p0,1.-float(a[j]))
        actual, _ = panel()
        summary = bounds(ctl,points,a,actual if idx is None else actual[idx])
        w,b = transfer(actual,contrast(logits[:,-10:]))
        model.fc.weight[-10:].copy_(w)
        model.fc.bias[-10:].copy_(b)
    summary.update(info)
    return actual,summary


@torch.no_grad()
def probe(x0, x, fc, g):
    # Slice the response of each retained group on its own dev images.
    change = (x-x0).view(g,-1,x.shape[-1])
    w = fc[:-10].reshape(g,10,-1)
    with strict():
        z = contrast(change@w.transpose(1,2)).double()
    return float(z.norm()/math.sqrt(len(x)))


def train(seq,arm):
    seed = 316100
    model = initialize(seed)
    head = JointReadout(512,100,"cuda")
    matrices, stages = {},[]
    for g, ids in enumerate(seq.fit):
        t = now()
        expand(model,10*g,seed)
        immutable = {k:q[:g*10].clone() for k,q in model.fc.state_dict().items()}
        probe_time = 0.
        if g:
            p = now()
            x0 = torch.cat([capture(model,seq.evalset,part)[0] for part in seq.valid[:g]])
            probe_time += now()-p
        idx = sample(seq.train,ids,g) if arm!="full" else None
        subset = ids if idx is None else ids[idx]
        target = subset if arm=="compact" else ids
        ctl = BlockStep(model,lambda:capture(model,seq.train,subset))
        memory = numerical_bytes([ctl,idx],model)
        opt = torch.optim.Adam(model.parameters(),lr=2.5e-5)
        checks = []
        for ep in range(15):
            epoch(model,opt,seq,g,seed,ep)
            xtrain, report = commit(ctl,lambda:capture(model,seq.train,target),
                                    idx if arm=="sketch" else None)
            checks.append(report)
        assert all(torch.equal(q[:g*10],immutable[k]) for k,q in model.fc.state_dict().items())
        opt_mem = numerical_bytes(opt,model)
        del ctl,opt
        if arm=="compact":
            xtrain = capture(model,seq.train,ids)[0]
        head.observe(xtrain,seq.lut[seq.train.y[ids]],10*(g+1))
        train_seconds = now()-t-probe_time
        f,raw,y = seq.evaluate(model,g)
        old = None
        if g:
            p = now()
            old = probe(x0,f[:len(x0)],model.fc.weight,g)
            del x0
            probe_time += now()-p
        for key,z in dict(raw=raw,unit=head(f)).items():
            matrices.setdefault(key,[]).append(score(z,y))
        endpoints = {k:metrics(m) for k,m in matrices.items()}
        stages.append(dict(train=train_seconds, probe=probe_time, opt=opt_mem, state=memory,
                           analytic=numerical_bytes(head,model), checks=checks, past=old))
        record(f"{seed}-{arm}.json",dict(seed=seed,order=42,arm=arm,matrices=matrices,
                                         stages=stages,endpoints=endpoints))
        print("progress",arm,g+1,round(train_seconds,2),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    seq = Sequence(Images("train"),42)
    for arm in ("full","sketch","compact"):
        path = OUT/f"316100-{arm}.json"
        if not path.is_file() or len(json.loads(path.read_text())["stages"])<10:
            train(seq,arm)
