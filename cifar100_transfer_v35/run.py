"""Counterfactual backbone steps and endpoint transfer into new classifier rows."""
from pathlib import Path
import importlib.util
import json
import sys

import torch
from torch.nn import functional as F

OUT = Path.cwd()
SOURCE = OUT.parent / "cifar100_feedback_v34"
sys.path.insert(0, str(SOURCE))
spec = importlib.util.spec_from_file_location("seq", SOURCE / "run.py")
seq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(seq)
stream, probe, base, previous, now = seq.stream, seq.probe, seq.base, seq.previous, seq.now


def fit(x, desired):
    x = x.double()
    y = desired.double()
    u = x.mean(0)
    v = y.mean(0)
    centered = x-u
    gram = centered.T @ centered
    gram.diagonal().add_(gram.trace()/len(gram))
    coef = torch.linalg.solve(gram, centered.T @ (y-v))
    return coef.float().T, (v-u @ coef).float()


class FixedDiagnostics:
    def __init__(self):
        self.total = 0
        self.prototypes = []

    def add(self, x, y):
        x = x.double()
        onehot = F.one_hot(y, 100).double()
        self.prototypes.append((onehot.T @ x)[self.total:self.total+10] / 450)
        if self.total == 0:
            self.xx = x.T @ x
            self.xy = x.T @ onehot
        else:
            self.xx += x.T @ x
            self.xy += x.T @ onehot
        self.total += 10

    def logits(self, x):
        p = torch.cat(self.prototypes)
        mean = p.mean(0)
        gram = self.xx - 450 * self.total * torch.outer(mean, mean)
        gram.diagonal().add_(gram.trace()/len(gram))
        weight = torch.linalg.solve(gram, self.xy[:, :self.total] - 450*mean[:, None])
        return {"ridge": (x.double()-mean) @ weight,
                "cosine": F.normalize(x.double()) @ F.normalize(p).T}


@torch.no_grad()
def retract(model, origin, data, g, arm, record):
    _, z = probe.readout(model, data, data.train[g])
    goal = z[:, -10:]
    desired = goal - goal.mean(1, keepdim=True)
    factor = 0. if arm == "fixed" else .5
    for p, p0 in origin:
        if factor:
            p.lerp_(p0, 1-factor)
        else:
            p.copy_(p0)
    x, before = probe.readout(model, data, data.train[g])
    if arm != "plain":
        w, b = fit(x, desired)
        model.fc.weight[-10:].copy_(w)
        model.fc.bias[-10:].copy_(b)
    with seq.live.runner.strict():
        out = F.linear(x, model.fc.weight[-10:], model.fc.bias[-10:])
        contrast = out-out.mean(1, keepdim=True)
        v = before[:, -10:]
        relative = lambda t: (t-desired).norm()/desired.norm().clamp_min(1e-8)
        record.append(torch.stack((relative(v-v.mean(1, keepdim=True)), relative(contrast),
                                  (goal.argmax(1)==v.argmax(1)).float().mean(),
                                  (goal.argmax(1)==out.argmax(1)).float().mean())))
    return x, contrast.square().mean().sqrt().clamp_min(1e-6)


def train(data, seed, arm):
    base.SEED = seed
    model = base.model_init()
    lut = previous.mapping(data, range(10))
    matrices = {"raw": [], "equal": []}
    if arm == "fixed":
        check = FixedDiagnostics()
        matrices.update(ridge=[], cosine=[])
    stages, scales = [], []
    for g in range(10):
        torch.cuda.reset_peak_memory_stats()
        t = now()
        previous.expand(model, g*10)
        old = {k: v[:10*g].clone() for k, v in model.fc.state_dict().items()}
        anchor = [(p, p.detach().clone()) for n, p in model.named_parameters() if not n.startswith("fc.")]
        opt = torch.optim.Adam(model.parameters(), lr=base.LR)
        checks = []
        extra_time = 0.
        for ep in range(15):
            assert previous.epoch(model, opt, data, g, lut, g*10, ep)["steps"] == 36
            begin = now()
            xtrain, scale = retract(model, anchor, data, g, arm, checks)
            extra_time += now()-begin
        total = now()-t
        assert all(torch.equal(v[:g*10], old[k]) for k, v in model.fc.state_dict().items())
        added = sum(p0.nbytes for p, p0 in anchor)
        if arm == "fixed":
            assert all(torch.equal(p, p0) for p, p0 in anchor)
        del opt, anchor
        peak = torch.cuda.max_memory_allocated()
        scales.append(scale)
        x, raw, y = seq.read(model, data, range(g+1), lut, data.decision)
        equal = raw.reshape(len(x), -1, 10)
        equal = ((equal-equal.mean(2, keepdim=True))/torch.stack(scales)[None, :, None]).flatten(1)
        outputs = {"raw": raw, "equal": equal}
        if arm == "fixed":
            check.add(xtrain, lut[data.y[data.train[g]]])
            outputs.update(check.logits(x))
        for head, z in outputs.items():
            matrices[head].append(stream.score(z, y))
        stages.append(dict(train=total, transfer=extra_time, peak=peak, added=added, scale=float(scale),
                           checks=torch.stack(checks).tolist()))
        endpoints = {k: stream.metrics(m) for k, m in matrices.items()}
        base.core.record(f"{seed}-{arm}.json", dict(seed=seed, arm=arm, matrices=matrices,
                                                    stages=stages, endpoints=endpoints))
        print(seed, arm, g+1, [round(m["acc"], 2) for m in endpoints.values()],
              round(endpoints["raw"]["last"],2), round(total, 1), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    base.SEED = 316100
    data = base.Images(tasks=10)
    for arm in ("half", "fixed", "plain"):
        path = OUT / f"{base.SEED}-{arm}.json"
        if not path.exists() or len(json.loads(path.read_text())["stages"]) < 10:
            train(data, base.SEED, arm)
