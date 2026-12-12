"""Use the missing group term of the likelihood as an update constraint."""
import importlib.util
import json
from pathlib import Path

import torch
from torch.nn import functional as F

OUT = Path.cwd()
source = OUT.parent / "cifar100_dual_v30/run.py"
spec = importlib.util.spec_from_file_location("dual", source)
dual = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dual)


def competition(z):
    d = z[:, -10:].logsumexp(1) - z[:, :-10].logsumexp(1)
    return F.softplus(-d)


class Risk(dual.Optimizer):
    def measure(self, head, inputs, output):
        if head.training:
            with torch.autocast("cuda", enabled=False):
                loss = competition(output.float()).mean()
                weights = [op.layer.weight for op in self.operators]
                self.gradients = torch.autograd.grad(loss, weights, retain_graph=True)


def verify():
    generator = torch.Generator().manual_seed(47)
    z = torch.randn(32, 20, generator=generator, dtype=torch.float64, requires_grad=True)
    y = torch.randint(0, 10, (32,), generator=generator)
    difference = F.cross_entropy(z, y + 10) - F.cross_entropy(z[:, 10:], y)
    error = difference - competition(z).mean()
    assert error.abs() < 1e-10
    assert torch.autograd.grad(error, z)[0].abs().max() < 1e-10


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    verify()
    seeds, arms = [316100], ["dual"]
    if (OUT / "confirm.json").is_file():
        seeds = json.loads((OUT / "confirm.json").read_text())["seeds"]
        assert seeds == list(range(316701, 316707))
        arms = ["dual", "adam"]
    for seed in seeds:
        dual.base.SEED = seed
        data = dual.base.Images(tasks=10)
        for old in (0, 1):
            dual.study(data, old, arms, Risk)
