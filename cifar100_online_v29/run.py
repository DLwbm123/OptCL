"""Constrain correction of each convolution on the current batch mean."""
import importlib.util
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

OUT = Path.cwd()
SOURCE = OUT.parent / "cifar100_repair_v28"
sys.path.insert(0, str(SOURCE))
spec = importlib.util.spec_from_file_location("repair_run", SOURCE / "run.py")
repair_run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(repair_run)
base = repair_run.base
margin = repair_run.margin
probe = repair_run.probe
now = repair_run.now


def mean_patch(layer, x):
    with torch.autocast("cuda", enabled=False):
        avg = x.mean(0, dtype=torch.float32, keepdim=True)
        patch = F.unfold(avg, layer.kernel_size, layer.dilation, layer.padding, layer.stride).mean(-1).T
        return F.normalize(patch, dim=0)


class MeanRepair:
    def __init__(self, layer, old, mean):
        self.layer = layer
        self.old = old.float()
        self.b = mean

    @torch.no_grad()
    def observe(self, layer, inputs):
        if layer.training:
            self.b = mean_patch(layer, inputs[0])

    def snapshot(self):
        return self.layer.weight.flatten(1) @ self.old

    def apply(self, before):
        weights = self.layer.weight.flatten(1)
        d = weights @ self.old - before
        u = self.old.T @ self.b
        alpha = 1.25
        # (alpha I - u u^T)^-1 (A^T - u b^T) via Sherman-Morrison.
        r = (self.old @ u - alpha * self.b) / (alpha - u.square().sum())
        weights.addmm_(d, self.old.T, alpha=-1 / alpha)
        weights.addmm_(d @ u, r.T, alpha=-1 / alpha)

    @property
    def nbytes(self):
        return self.old.nbytes + self.b.nbytes


class OnlineStep(repair_run.Step):
    def step(self):
        if self.checks is None:
            self.reference = {op.layer: op.b.double() for op in self.operators}
        super().step()


@torch.no_grad()
def initial(model, data, new, history):
    means = {}

    def collect(m, inputs):
        x = inputs[0]
        total = x.sum(0, dtype=torch.float32, keepdim=True)
        if m in means:
            means[m].add_(total)
        else:
            means[m] = total

    hooks = [layer.register_forward_pre_hook(collect) for layer in history]
    try:
        moments = probe.Moments.measure(*probe.readout(model, data, data.train[new]))
    finally:
        for hook in hooks:
            hook.remove()
    return moments, {layer: mean_patch(layer, value) for layer, value in means.items()}


def study(data, old, arms):
    model = margin.transport.prefix(data, old, base.SEED)
    start = now()
    a, history = repair_run.measure(model, data, old, probe.readout, probe.Moments)
    b, fixed = initial(model, data, 1 - old, history)
    policy = margin.Margin(margin.transport.Transport(a, b))
    write_seconds = now() - start
    repair_run.previous.expand(model, 10)
    checkpoint = {k: v.clone() for k, v in model.state_dict().items()}
    for name in arms:
        if (OUT / f"{base.SEED}-{old}-{name}.json").is_file():
            continue
        model.load_state_dict(checkpoint)
        operators = [MeanRepair(layer, matrix, fixed[layer]) for layer, matrix in history.items()]
        if name == "adam":
            operators = []
        hooks = []
        if name == "online":
            hooks = [op.layer.register_forward_pre_hook(op.observe) for op in operators]
        opt = OnlineStep(model, operators, None, True)
        if not operators:
            opt.checks = []
        try:
            repair_run.train(data, model, old, name, opt, policy, write_seconds)
        finally:
            for hook in hooks:
                hook.remove()


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    seeds, arms = [316100], ["online", "static"]
    if (OUT / "confirm.json").is_file():
        seeds = json.loads((OUT / "confirm.json").read_text())["seeds"]
        assert seeds == list(range(316501, 316507))
        arms = ["online", "adam"]
    for seed in seeds:
        base.SEED = seed
        data = base.Images(tasks=10)
        for old in (0, 1):
            study(data, old, arms)
