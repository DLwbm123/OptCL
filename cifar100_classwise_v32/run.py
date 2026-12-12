"""Match live class-conditional convolutional responses to the candidate step."""
import importlib.util
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

OUT = Path.cwd()
SOURCE = OUT.parent / "cifar100_repair_v28"
sys.path.insert(0, str(SOURCE))
spec = importlib.util.spec_from_file_location("runner", SOURCE / "run.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
base, margin = runner.base, runner.margin
now = runner.now


class Batch:
    """Expose labels of the current training batch only, with the v23 sampler."""
    def __init__(self, data, new):
        self.data = data
        self.new_labels = data.groups[new]
        self.y, self.train, self.decision = data.y, data.train, data.decision
        self.groups = data.groups

    def batches(self, indices, seed=None):
        for x, y in self.data.batches(indices, seed):
            if seed is not None:
                self.membership = (y[:, None] == self.new_labels[None, :]).float().T
            yield x, y


class LiveBasis:
    def __init__(self, layer, basis, batch):
        self.layer = layer
        self.old = basis.float()
        self.batch = batch

    @torch.no_grad()
    def observe(self, layer, inputs):
        if not layer.training:
            return
        with torch.autocast("cuda", enabled=False):
            x = inputs[0]
            sums = (self.batch.membership @ x.float().flatten(1)).reshape(10, *x.shape[1:])
            b = F.unfold(sums, layer.kernel_size, layer.dilation, layer.padding, layer.stride).mean(2).T
            self.current = F.normalize(b, dim=0)

    def snapshot(self):
        return self.layer.weight.flatten(1) @ self.old

    def apply(self, before):
        weight = self.layer.weight.flatten(1)
        d = weight @ self.old - before
        weight.addmm_(d, self.right, alpha=-1)
        self.right = None
        self.current = None

    @property
    def nbytes(self):
        return self.old.nbytes


class Step(runner.Step):
    @torch.no_grad()
    def step(self):
        if not self.operators:
            self.optimizer.step()
            return
        with runner.strict():
            # Batch the small systems across layers. The last partial batch can miss classes.
            current = [op.current.double() for op in self.operators]
            old = [op.old.double() for op in self.operators]
            gram = torch.stack([b.T @ b for b in current])
            gram.diagonal(dim1=-2, dim2=-1).add_(1e-7)
            cross = torch.stack([b.T @ a for b, a in zip(current, old)])
            weights = torch.linalg.solve_ex(gram, cross).result
            residuals = [a - b @ w for a, b, w in zip(old, current, weights.unbind())]
            small = torch.stack([r.T @ r for r in residuals])
            small.diagonal(dim1=-2, dim2=-1).add_(.25)
            inverse = torch.linalg.inv_ex(small).inverse
            for op, r, inv in zip(self.operators, residuals, inverse.unbind()):
                op.right = (inv @ r.T).float()
            if self.checks is None:
                self.reference = {op.layer: b for op, b in zip(self.operators, current)}
            super().step()


def study(data, old, arms):
    new = 1 - old
    model = margin.transport.prefix(data, old, base.SEED)
    start = now()
    a, history = runner.measure(model, data, old, runner.probe.readout, runner.probe.Moments)
    b = runner.probe.Moments.measure(*runner.probe.readout(model, data, data.train[new]))
    policy = margin.Margin(margin.transport.Transport(a, b))
    batch = Batch(data, new)
    operators = [LiveBasis(layer, basis, batch) for layer, basis in history.items()]
    write_seconds = now() - start
    runner.previous.expand(model, 10)
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    for name in arms:
        if (OUT / f"{base.SEED}-{old}-{name}.json").exists():
            continue
        model.load_state_dict(initial)
        active = operators if name == "live" else []
        opt = Step(model, active, None, True)
        hooks = [op.layer.register_forward_pre_hook(op.observe) for op in active]
        try:
            runner.train(batch, model, old, name, opt, policy, write_seconds)
        finally:
            for hook in hooks:
                hook.remove()


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    seeds, arms = [316100], ["live"]
    if (OUT / "confirm.json").is_file():
        seeds = json.loads((OUT / "confirm.json").read_text())["seeds"]
        assert seeds == list(range(316801, 316807))
        arms = ["live", "adam"]
    for seed in seeds:
        base.SEED = seed
        data = base.Images(tasks=10)
        for old in (0, 1):
            study(data, old, arms)
