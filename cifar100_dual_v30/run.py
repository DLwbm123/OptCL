"""Constrain the actual Adam correction using two live output differentials."""
import importlib.util
import json
from pathlib import Path
import sys

import torch

OUT = Path.cwd()
SOURCE = OUT.parent / "cifar100_repair_v28"
sys.path.insert(0, str(SOURCE))
spec = importlib.util.spec_from_file_location("runner", SOURCE / "run.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
base, margin = runner.base, runner.margin
now = runner.now


def inner(a, b):
    return (a * b).sum(dim=1, keepdim=True)


class Dual:
    def __init__(self, layer, basis):
        self.layer = layer
        self.old = basis.float()

    def inverse(self, vector):
        return vector - 0.8 * ((vector @ self.old) @ self.old.T)

    def apply(self, prior, q, audit):
        weight = self.layer.weight.flatten(1)
        g = self.layer.weight.grad.flatten(1)
        step_on_old = weight @ self.old - prior
        correction = -0.8 * (step_on_old @ self.old.T)
        hg = self.inverse(g)
        denom = inner(g, hg).clamp_min(1e-30)
        correction -= hg * (inner(g, correction) / denom)
        if q is not None:
            hq = self.inverse(q)
            hq -= hg * (inner(g, hq) / denom)
            residual = inner(q, hq)
            factor = inner(q, correction) / residual.clamp_min(1e-30)
            correction -= hq * torch.where(residual > 1e-6 * inner(q, q), factor, 0.)
        if audit is None:
            weight.add_(correction)
            return
        candidate = weight.clone()
        weight.add_(correction)
        delta = candidate - audit
        actual = weight - candidate
        relative = lambda vector: float(inner(vector, actual).abs().sum() /
                                        (vector.norm() * delta.norm()).clamp_min(1e-20))
        return dict(ce_leak=relative(g), competition_leak=relative(q) if q is not None else None,
                    repair_ratio=float(actual.norm() / delta.norm().clamp_min(1e-20)),
                    old_ratio=float(((weight - audit) @ self.old).norm() /
                                    (delta @ self.old).norm().clamp_min(1e-20)))

    @property
    def nbytes(self):
        return self.old.nbytes


class Optimizer:
    def __init__(self, model, operators, dual):
        self.optimizer = torch.optim.Adam(model.parameters(), lr=base.LR)
        self.operators = operators
        self.dual = dual
        self.checks = []
        self.gradients = None

    def zero_grad(self):
        self.optimizer.zero_grad()

    def measure(self, head, inputs, output):
        if not head.training:
            return
        with torch.autocast("cuda", enabled=False):
            z = output.float()
            gap = z[:, -10:].logsumexp(1) - z[:, :-10].logsumexp(1)
            weights = [op.layer.weight for op in self.operators]
            self.gradients = torch.autograd.grad(gap.mean(), weights, retain_graph=True)

    @torch.no_grad()
    def step(self):
        if not self.operators:
            self.optimizer.step()
            return
        with runner.strict():
            check = not self.checks
            audits = [op.layer.weight.flatten(1).clone() if check else None for op in self.operators]
            snapshots = [op.layer.weight.flatten(1) @ op.old for op in self.operators]
            self.optimizer.step()
            for i, op in enumerate(self.operators):
                q = self.gradients[i].flatten(1) if self.dual else None
                stats = op.apply(snapshots[i], q, audits[i])
                if check:
                    self.checks.append(stats)
            self.gradients = None
            if check:
                assert max(r["ce_leak"] for r in self.checks) < 1e-3
                if self.dual:
                    assert max(r["competition_leak"] for r in self.checks) < 1e-3


def study(data, old, arms, optimizer_factory=None):
    model = margin.transport.prefix(data, old, base.SEED)
    start = now()
    a, history = runner.measure(model, data, old, runner.probe.readout, runner.probe.Moments)
    b = runner.probe.Moments.measure(*runner.probe.readout(model, data, data.train[1 - old]))
    policy = margin.Margin(margin.transport.Transport(a, b))
    operators = [Dual(layer, matrix) for layer, matrix in history.items()]
    write_seconds = now() - start
    runner.previous.expand(model, 10)
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    for name in arms:
        if (OUT / f"{base.SEED}-{old}-{name}.json").is_file():
            continue
        model.load_state_dict(initial)
        factory = optimizer_factory or Optimizer
        opt = factory(model, operators if name != "adam" else [], name == "dual")
        hook = model.fc.register_forward_hook(opt.measure) if opt.dual else None
        try:
            runner.train(data, model, old, name, opt, policy, write_seconds)
        finally:
            if hook is not None:
                hook.remove()


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    seeds, arms = [316100], ["dual", "ce"]
    if (OUT / "confirm.json").is_file():
        seeds = json.loads((OUT / "confirm.json").read_text())["seeds"]
        assert seeds == list(range(316601, 316607))
        arms = ["dual", "adam"]
    for seed in seeds:
        base.SEED = seed
        data = base.Images(tasks=10)
        for old in (0, 1):
            study(data, old, arms)
