"""Allocate motion between the shared feature map and the ten incoming rows."""
from pathlib import Path
import importlib.util
import json

import torch
from torch.nn import functional as F

OUT = Path.cwd()
spec = importlib.util.spec_from_file_location("joint", OUT.parent/"cifar100_joint_v38/run.py")
joint = importlib.util.module_from_spec(spec)
spec.loader.exec_module(joint)
v, base, previous, now = joint.v, joint.base, joint.previous, joint.now


def contrast(z):
    return z-z.mean(1, keepdim=True)


class Integrate:
    def __init__(self):
        self.gram = self.right = None
        self.n = 0

    def add(self, x0, x1, y):
        # Uniform t. E[t] = 1/2; Var(t) = 1/12.
        delta = x1-x0
        center = (x1+x0)/2
        gram = center.T @ center + delta.T @ delta/12
        right = center.T @ F.one_hot(y, 100).double()
        self.gram = gram if self.n == 0 else self.gram+gram
        self.right = right if self.n == 0 else self.right+right
        self.n += len(x0)
        classes = self.n//450
        mu = self.right.sum(1)/self.n
        centered = self.gram-self.n*torch.outer(mu, mu)
        centered.diagonal().add_(centered.trace()/len(mu))
        rhs = self.right[:, :classes]-450*mu[:, None]
        self.w = torch.linalg.solve(centered, rhs)
        self.mu = mu

    def score(self, x):
        return (x-self.mu) @ self.w


class Budget:
    def __init__(self, x):
        self.x = x
        self.design = x.double()
        self.mean = self.design.mean(0)
        self.design -= self.mean
        gram = self.design.T @ self.design
        self.reg = gram.trace()/len(gram)
        gram.diagonal().add_(self.reg)
        self.factor = torch.linalg.cholesky(gram)

    def fraction(self, d):
        y = d.double()
        centered = y-y.mean(0)
        rhs = self.design.T @ centered
        coeff = torch.cholesky_solve(rhs, self.factor)
        remainder = (self.design @ coeff-centered).square().sum() + self.reg*coeff.square().sum()
        return float((remainder/y.square().sum().clamp_min(1e-14)).clamp(0, 1))


@torch.no_grad()
def adjust(model, origin, budget, data, g, arm, ep):
    ids = data.train[g]
    if arm == "adam":
        return (v.probe.readout(model, data, ids)[0] if ep == 14 else None), []
    xprop, raw = v.probe.readout(model, data, ids)
    target = contrast(raw[:, -10:])
    with v.seq.live.runner.strict():
        delta = contrast((xprop-budget.x) @ model.fc.weight[-10:].T)
        measured = budget.fraction(delta)
        a = measured if arm == "adaptive" else .5
        for p, p0 in origin:
            p.lerp_(p0, 1.-a)
        xnew, _ = v.probe.readout(model, data, ids)
        w, b = v.fit(xnew, target)
        model.fc.weight[-10:].copy_(w)
        model.fc.bias[-10:].copy_(b)
        after = F.linear(xnew, w, b)
        feature_error = ((xnew-budget.x) - a*(xprop-budget.x)).norm() / (xprop-budget.x).norm().clamp_min(1e-8)
        pred_error = (target-after).norm()/target.norm().clamp_min(1e-8)
        assert torch.isfinite(after).all()
        return xnew, [measured, a, float(feature_error), float(pred_error)]


def train(data, seed, arm):
    base.SEED = seed
    model = base.model_init()
    lut = previous.mapping(data, range(10))
    matrices, stages = {}, []
    direct, integral = Integrate(), Integrate()
    for g in range(10):
        torch.cuda.reset_peak_memory_stats()
        t = now()
        previous.expand(model, g*10)
        old = {k: q[:10*g].clone() for k, q in model.fc.state_dict().items()}
        anchor = [(p, p.detach().clone()) for n, p in model.named_parameters() if not n.startswith("fc.")]
        x0, _ = v.probe.readout(model, data, data.train[g])
        budget = Budget(x0)
        opt = torch.optim.Adam(model.parameters(), lr=base.LR)
        checks = []
        for ep in range(15):
            assert previous.epoch(model, opt, data, g, lut, g*10, ep)["steps"] == 36
            xtrain, check = adjust(model, anchor, budget, data, g, arm, ep)
            checks.append(check)
        assert all(torch.equal(q[:g*10], old[k]) for k, q in model.fc.state_dict().items())
        del opt, anchor, budget
        start, end = F.normalize(x0.double()), F.normalize(xtrain.double())
        target = lut[data.y[data.train[g]]]
        direct.add(end, end, target)
        integral.add(start, end, target)
        seconds = now()-t
        stages.append(dict(train=seconds, peak=torch.cuda.max_memory_allocated(), checks=checks))
        x, raw, y = v.seq.read(model, data, range(g+1), lut, data.decision)
        x = F.normalize(x.double())
        unit, path = direct.score(x), integral.score(x)
        outputs = dict(raw=raw, unit=unit, align=joint.aligned(raw, unit),
                       path=path, path_align=joint.aligned(raw, path))
        for key, z in outputs.items():
            matrices.setdefault(key, []).append(v.stream.score(z, y))
        endpoints = {k: v.stream.metrics(m) for k, m in matrices.items()}
        base.core.record(f"{seed}-{arm}.json", dict(seed=seed, arm=arm, matrices=matrices,
                                                     stages=stages, endpoints=endpoints))
        print(arm, g+1, [round(m["acc"],2) for m in endpoints.values()],
              round(seconds, 2), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    base.SEED = 316100
    data = base.Images(tasks=10)
    for arm in ("adaptive", "half", "adam"):
        path = OUT / f"{base.SEED}-{arm}.json"
        if not path.exists() or len(json.loads(path.read_text())["stages"]) < 10:
            train(data, base.SEED, arm)
