"""Causal hybrids, constrained allocation and transfer at epoch boundaries."""
import importlib.util
from pathlib import Path
import json
import sys

import torch
from torch.nn import functional as F
from split import allocate

OUT = Path.cwd()
spec = importlib.util.spec_from_file_location("scalar", OUT.parent/"cifar100_innovation_v39/run.py")
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)
v, base, previous, now = s.v, s.base, s.previous, s.now


def group(name):
    if name.startswith("layer4."):
        return 0
    if name.startswith("layer3."):
        return 1
    return 2


@torch.no_grad()
def prepare(model, data, g):
    first, second = [], []
    hooks = [m.register_forward_pre_hook(lambda _, x, dest=dest: dest.append(x[0].detach().clone()))
             for m, dest in ((model.layer3, first), (model.layer4, second))]
    try:
        x, _ = v.probe.readout(model, data, data.train[g])
    finally:
        for h in hooks:
            h.remove()
    return first, second, s.Budget(x)


@torch.no_grad()
def revise(model, data, g, state, origin, arm):
    first, second, budget = state
    end, raw = v.probe.readout(model, data, data.train[g])
    last, middle = [], []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for x, y in zip(first, second):
            last.append(model.avgpool(model.layer4(y)).flatten(1).float())
            middle.append(model.avgpool(model.layer4(model.layer3(x))).flatten(1).float())
    points = [budget.x, torch.cat(last), torch.cat(middle), end]
    with v.seq.live.runner.strict():
        a, interpolation, info = allocate(points, model.fc.weight, budget, arm)
        for p, reference, j in origin:
            p.lerp_(reference, 1.-float(a[j]))
        x, _ = v.probe.readout(model, data, data.train[g])
        target = s.contrast(raw[:, -10:])
        w, b = v.fit(x, target)
        model.fc.weight[-10:].copy_(w)
        model.fc.bias[-10:].copy_(b)
        after = F.linear(x, w, b)
        info["nonlinear"] = float((x-interpolation).norm() / (end-budget.x).norm().clamp_min(1e-8))
        info["fit"] = float((target-after).norm()/target.norm().clamp_min(1e-8))
        return x, info


def train(data, arm):
    model = base.model_init()
    lut = previous.mapping(data, range(10))
    direct = s.Integrate()
    matrices, stages = {}, []
    for g in range(10):
        torch.cuda.reset_peak_memory_stats()
        t = now()
        previous.expand(model, g*10)
        old = {k: q[:10*g].clone() for k, q in model.fc.state_dict().items()}
        anchor = [(p, p.detach().clone(), group(n)) for n, p in model.named_parameters() if not n.startswith("fc.")]
        state = prepare(model, data, g)
        opt = torch.optim.Adam(model.parameters(), lr=base.LR)
        checks = []
        for ep in range(15):
            assert previous.epoch(model, opt, data, g, lut, g*10, ep)["steps"] == 36
            xtrain, check = revise(model, data, g, state, anchor, arm)
            checks.append(check)
        assert all(torch.equal(q[:g*10], old[k]) for k, q in model.fc.state_dict().items())
        del opt, anchor, state
        end = F.normalize(xtrain.double())
        direct.add(end, end, lut[data.y[data.train[g]]])
        seconds = now()-t
        stages.append(dict(train=seconds, peak=torch.cuda.max_memory_allocated(), checks=checks))
        x, raw, y = v.seq.read(model, data, range(g+1), lut, data.decision)
        z = direct.score(F.normalize(x.double()))
        for key, value in dict(raw=raw, unit=z, align=s.joint.aligned(raw,z)).items():
            matrices.setdefault(key, []).append(v.stream.score(value, y))
        endpoints = {k: v.stream.metrics(m) for k, m in matrices.items()}
        base.core.record(f"{base.SEED}-{arm}.json", dict(seed=base.SEED, arm=arm, matrices=matrices,
                                                          stages=stages, endpoints=endpoints))
        print(arm, g+1, [round(m["acc"], 2) for m in endpoints.values()],
              round(seconds, 2), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    base.SEED = 316100
    data = base.Images(tasks=10)
    for arm in ("coupled", "diagonal", "memory"):
        path = OUT / f"{base.SEED}-{arm}.json"
        if not path.exists() or len(json.loads(path.read_text())["stages"]) < 10:
            train(data, arm)
