from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path.cwd().parent))
from response_optimizer.cifar import (OUT, Sequence, Images, initialize, expand, capture, epoch, strict,
                                      score, metrics, record, now)
from response_optimizer.blocks import BlockStep
from response_optimizer.qp import gram, box_minimum
from response_optimizer.readout import JointReadout
from risk import Competition
from dual import solve, value


def base_quadratic(features, fc, budget):
    # Column order: last, middle, first residual groups.
    rows = torch.stack([f-g for f, g in zip(features[1:], features[:-1])])
    current = rows @ fc[-10:].T
    centered = (current-current.mean(-1, keepdim=True)).double()
    d = centered - centered.mean(1, keepdim=True)
    rhs = budget.design.T @ d.transpose(0, 1).flatten(1)
    coeff = torch.cholesky_solve(rhs, budget.factor)
    residual = d - (budget.design @ coeff).reshape(len(budget.x), 3, 10).transpose(0, 1)
    k = gram(centered, residual)
    k = (k + k.T)/2
    g = gram(centered, centered)
    if len(fc) > 10:
        old = (rows @ fc[:-10].T).reshape(3, len(budget.x), -1, 10)
        old = (old-old.mean(-1, keepdim=True)).double()
        g += gram(old, old)/old.size(2)
    return k.cpu().numpy(), g.cpu().numpy()


@torch.no_grad()
def correct(model, panel, ctl, risk, arm):
    cand, z = panel()
    points = ctl.proposal(cand)
    with strict():
        k, g = base_quadratic(points,model.fc.weight,ctl)
        base, _ = box_minimum(k,g)
        first = g/k.sum(), k.sum(1)/k.sum()
        if risk is None:
            a = base
            log = dict(loss=value(first,a),dual=0.,gap=0.)
        else:
            q = risk.predict(points)
            a, log = solve(first,q,arm)
            if arm=="control":
                assert abs(value(first,a)-value(first,base))<1.e-8
                a = base
            log["unrestricted"] = value(q,base)
            log["predicted_ratio"] = value(q,a)
        ctl.fixed = a
        x, fit = ctl.commit(cand,z,lambda:panel()[0],None)
        log.update(fit)
        ctl.fixed = None
        if risk is not None:
            log.update(risk.log(a,x))
    return x,log


def train(seq, arm):
    seed = 316100
    model = initialize(seed)
    head = JointReadout(512,100,"cuda")
    stages, matrices = [], {}
    for g,ids in enumerate(seq.fit):
        torch.cuda.reset_peak_memory_stats()
        start = now()
        expand(model,10*g,seed)
        old = {k:w[:10*g].clone() for k,w in model.fc.state_dict().items()}

        def panel():
            return capture(model,seq.train,ids)

        ctl = BlockStep(model,panel)
        y = seq.lut[seq.train.y[ids]]
        risk = Competition(head,y,ctl.x) if g else None
        opt = torch.optim.Adam(model.parameters(),lr=2.5e-5)
        checks = []
        for ep in range(15):
            epoch(model,opt,seq,g,seed,ep)
            x,log = correct(model,panel,ctl,risk,arm)
            checks.append(log)
        assert all(torch.equal(w[:10*g],old[k]) for k,w in model.fc.state_dict().items())
        del opt,risk,ctl
        head.observe(x,y,(g+1)*10)
        stages.append(dict(train=now()-start,peak=torch.cuda.max_memory_allocated(),checks=checks))
        f,raw,labels = seq.evaluate(model,g)
        for name, output in dict(raw=raw,unit=head(f)).items():
            matrices.setdefault(name,[]).append(score(output,labels))
        endpoints = {name:metrics(m) for name,m in matrices.items()}
        record(f"{seed}-{arm}.json",dict(arm=arm,seed=seed,order=42,stages=stages,
                                         endpoints=endpoints,matrices=matrices))
        print("progress",arm,g+1,round(stages[-1]["train"],2),flush=True)


if __name__=="__main__":
    import json
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    seq = Sequence(Images("train"),42)
    for arm in ("control","guard","balanced"):
        path = OUT/f"316100-{arm}.json"
        if not path.exists() or len(json.loads(path.read_text())["stages"])<10:
            train(seq,arm)
