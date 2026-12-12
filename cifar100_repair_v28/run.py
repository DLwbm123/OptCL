"""Paired convolutional step repair, independently of the score correction."""
import importlib.util
from pathlib import Path

import numpy as np
import torch

from repair import Repair, checked_step, measure

OUT = Path.cwd()
source = OUT.parent / "cifar100_margin_v27/run.py"
spec = importlib.util.spec_from_file_location("margin", source)
margin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(margin)
base = margin.base
previous = margin.previous
probe = margin.probe
now = margin.now
strict = base.spectral.previous.strict_fp32


class Step:
    def __init__(self, model, operators, reference, preserve):
        self.optimizer = torch.optim.Adam(model.parameters(), lr=base.LR)
        self.operators = operators
        self.reference = reference
        self.preserve = preserve
        self.checks = None

    def zero_grad(self):
        self.optimizer.zero_grad()

    @torch.no_grad()
    def step(self):
        with strict():
            if self.checks is None:
                self.checks = checked_step(self.optimizer, self.operators, self.reference)
                self.reference = None
                assert max(c["repair_ratio"] for c in self.checks) <= 1.001
                if self.preserve:
                    assert max(c["new_leak"] for c in self.checks) < 1e-3
                return
            projections = [op.snapshot() for op in self.operators]
            self.optimizer.step()
            for op, projection in zip(self.operators, projections):
                op.apply(projection)


def train(data, model, old, name, opt, policy, write_seconds):
    new = 1 - old
    lut = previous.mapping(data, [old, new])
    indices = torch.cat((data.decision[old], data.decision[new]))
    target = lut[data.y[indices]]
    original = {k: v[:10].clone() for k, v in model.fc.state_dict().items()}
    rows = []
    for ep in range(15):
        start = now()
        handle = model.fc.register_forward_hook(policy.observe)
        try:
            summary = previous.epoch(model, opt, data, new, lut, 10, ep)
        finally:
            handle.remove()
        offsets, info = policy.offsets()
        seconds = now() - start
        assert info["count"] == 4500 and summary["steps"] == 36
        x, raw = probe.readout(model, data, indices)
        adjusted = raw.clone()
        adjusted[:, 10:] += (policy.shift(model.fc, x) + offsets["standard"])[:, None]
        scores = {"raw": raw, "standard": adjusted}
        results = {k: margin.transport.accuracy(z, target, 10) for k, z in scores.items()}
        rows.append(dict(accuracy=results, online=info, seconds=seconds))
    assert all(torch.equal(v[:10], original[k]) for k, v in model.fc.state_dict().items())
    path = OUT / f"{base.SEED}-{old}-{name}.npz"
    with path.with_suffix(".part").open("wb") as stream:
        np.savez_compressed(stream, ids=indices.cpu().numpy(), y=target.cpu().numpy(),
                            **{k: z.cpu().numpy() for k, z in scores.items()})
    path.with_suffix(".part").replace(path)
    base.core.record(path.with_suffix(".json").name,
                     dict(seed=base.SEED, old=old, rows=rows, write_seconds=write_seconds,
                          checks=opt.checks, memory_bytes=sum(op.nbytes for op in opt.operators)))
    print(base.SEED, old, name, results, flush=True)


def study(data, old):
    model = margin.transport.prefix(data, old, base.SEED)
    start = now()
    a, history = measure(model, data, old, probe.readout, probe.Moments)
    b, arriving = measure(model, data, 1 - old, probe.readout, probe.Moments)
    policy = margin.Margin(margin.transport.Transport(a, b))
    write_seconds = now() - start
    previous.expand(model, 10)
    start_model = {k: v.clone() for k, v in model.state_dict().items()}
    for name, preserve in (("preserve", True), ("control", False)):
        if (OUT / f"{base.SEED}-{old}-{name}.json").is_file():
            continue
        model.load_state_dict(start_model)
        start = now()
        operators = [Repair(layer, matrix, arriving[layer], preserve) for layer, matrix in history.items()]
        opt = Step(model, operators, arriving, preserve)
        train(data, model, old, name, opt, policy, write_seconds + now() - start)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    data = base.Images(tasks=10)
    for old in (0, 1):
        study(data, old)
