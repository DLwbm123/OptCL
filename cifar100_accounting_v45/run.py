"""Development-only accounting of prefix drift and future competition."""
from pathlib import Path
import sys
import math

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path.cwd().parent))
from response_optimizer.cifar import (OUT, now, Images, Sequence, record, initialize, expand, capture,
                                      epoch, strict, score, metrics)
from response_optimizer.engine import controller, BlockStep, JointReadout


def count(mask):
    return int(mask.sum())


def breakdown(y, z00, z10, z01, z11, zall):
    # Scores are exactly those used for top-1 predictions, including BF16
    # quantization in the raw head. Promote to float64 before taking differences.
    correct = [z.argmax(1)==y for z in (z00, z10, z01, z11, zall)]
    n0, n1, n2, n3, nf = [count(c) for c in correct]
    delta = z10.double()-z00.double()
    delta = delta-delta.mean(1, keepdim=True)
    target = y[:,None]
    runner = z00.double().scatter(1, target, -torch.inf).amax(1)
    margin = z00.double().gather(1, target).squeeze(1)-runner
    l2 = margin > math.sqrt(2)*delta.norm(dim=1)
    linf = margin > 2*delta.abs().amax(1)
    actual = correct[0] & correct[1]
    assert not ((l2|linf)&~actual).any()
    assert not (correct[-1]&~correct[-2]).any()
    out = dict(n=len(y), birth=n0, retained_prefix= n1, old_x_new_w=n2, final_prefix=n3,
               final=nf, feature=(n0-n1+n2-n3)/2, refit=(n0-n2+n1-n3)/2,
               competition=n3-nf, cert2=count(l2), certinf=count(linf),
               retained=count(actual), gains=count(correct[1]&~correct[0]))
    assert out["feature"]+out["refit"]+out["competition"]==n0-nf
    return out


@torch.no_grad()
def finish(archive, head, x, raw, y, arm):
    layers = {"unit":[]}
    if arm!="frozen":
        layers["raw"]=[]
    z = head(x)
    f = head.features(x)
    for i,(f0, raw0, z0, w, b, target) in enumerate(archive):
        k = 10*(i+1)
        sel = (y//10)==i
        assert torch.equal(target, y[sel]) and len(target)==500
        first = f[sel]@w+b
        second = (f0@head.coef+head.intercept)[:, :k]
        layers["unit"].append(breakdown(target,z0,first,second,z[sel,:k],z[sel]))
        if arm!="frozen":
            layers["raw"].append(breakdown(target,raw0,raw[sel,:k],raw0,raw[sel,:k],raw[sel]))
    if arm=="frozen":
        assert all(rec["feature"]==0 for rec in layers["unit"])
    else:
        assert all(rec["refit"]==0 for rec in layers["raw"])
    return layers


def train(seq, seed, arm):
    model = initialize(seed)
    head = JointReadout(512, 100, "cuda")
    archive, stages, matrices = [], [], {}
    for g, ids in enumerate(seq.fit):
        start = now()
        expand(model, 10*g, seed)
        old = {k:p[:10*g].clone() for k,p in model.fc.state_dict().items()}

        def panel():
            return capture(model, seq.train, ids)

        ctl = controller(arm, model, panel)
        opt = None
        if arm!="frozen":
            opt = torch.optim.Adam(model.parameters(), lr=2.5e-5)
            for ep in range(15):
                epoch(model, opt, seq, g, seed, ep)
                if ctl is None:
                    continue
                cand, logits = panel()
                block = isinstance(ctl, BlockStep)
                extra = ctl.proposal(cand) if block and ctl.fixed is None else None
                with strict():
                    xtrain, _ = ctl.commit(cand, logits, lambda:panel()[0], extra if block else 1)
                del cand, logits, extra
        if ctl is None:
            xtrain = panel()[0]
        del ctl,opt
        assert all(torch.equal(p[:10*g], old[k]) for k,p in model.fc.state_dict().items())
        head.observe(xtrain,seq.lut[seq.train.y[ids]],10*(g+1))
        stages.append(dict(train=now()-start))
        x, raw, y = seq.evaluate(model,g)
        z = head(x)
        matrices.setdefault("unit",[]).append(score(z,y))
        if arm!="frozen":
            matrices.setdefault("raw",[]).append(score(raw,y))
        if g<9:
            sl = (y//10)==g
            archive.append((head.features(x[sl]), raw[sl], z[sl],
                            head.coef.clone(), head.intercept.clone(), y[sl]))
        print("progress",arm,g+1,flush=True)
    with strict():
        shifts = finish(archive,head,x,raw,y,arm)
    endpoints = {key:metrics(matrix) for key,matrix in matrices.items()}
    for key, vals in shifts.items():
        assert abs(sum(s["birth"]-s["final"] for s in vals)/45 + endpoints[key]["bwt"])<1.e-10
    record(f"{seed}-{arm}.json", dict(arm=arm, seed=seed, order=42, matrices=matrices,
                                     endpoints=endpoints, shifts=shifts, stages=stages))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    seq = Sequence(Images("train"),42)
    for arm in ("block","vector","scalar","adam","frozen"):
        if not (OUT/f"316100-{arm}.json").exists():
            train(seq,316100,arm)
