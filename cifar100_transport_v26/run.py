"""Jointly score common-row variants on one unchanged within-task gradient stream."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch

OUT = Path.cwd()
SOURCE = OUT.parent / "cifar100_pycil_v23"
PROBE = OUT.parent / "cifar100_competition_v25"
sys.path.insert(0, str(PROBE))
spec = importlib.util.spec_from_file_location("probe", PROBE / "run.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
previous = probe.previous
base = previous.base
now = base.spectral.now


class Transport:
    def __init__(self, old, new):
        self.slope, self.bias = probe.fit(old, new)
        self.scale = old.scale.float()
        self.anchor = new.mean.float() @ self.slope + self.bias
        self.total = torch.zeros_like(self.anchor)
        self.count = 0

    @torch.no_grad()
    def observe(self, head, inputs):
        x = inputs[0]
        with torch.autocast("cuda", enabled=False):
            self.total.add_((x.float() @ self.slope + self.bias).sum())
        self.count += len(x)

    def reset(self):
        self.total.zero_()
        self.count = 0

    def drift(self):
        return self.total / self.count - self.anchor

    @torch.no_grad()
    def score(self, head, x, raw):
        w, b = probe.match_means(head)
        centered = x @ w + b
        signal = x @ self.slope + self.bias
        fixed = centered + self.scale * signal
        scores = {"raw": raw}
        for key, shift in (("centered", centered), ("fixed", fixed),
                           ("transport", fixed - self.scale * self.drift())):
            out = raw.clone()
            out[:, -10:] += shift[:, None]
            scores[key] = out
        return scores, signal


def accuracy(scores, target, known):
    pred = scores.argmax(1)
    result = {}
    for name, mask in (("old", target < known), ("new", target >= known)):
        result[name] = 100 * int((pred[mask] == target[mask]).sum()) / int(mask.sum())
    return result


def prefix(data, old, seed):
    model = base.model_init()
    previous.expand(model, 0)
    if seed == 316100:
        model.load_state_dict(torch.load(SOURCE / f"prefix-{old}.pt", weights_only=True))
    else:
        opt = torch.optim.Adam(model.parameters(), lr=base.LR)
        lut = previous.mapping(data, [old])
        for ep in range(15):
            previous.epoch(model, opt, data, old, lut, 0, ep)
    return model


def fit_boundary(model, data, old, new):
    history = probe.Moments.measure(*probe.readout(model, data, data.train[old]))
    arriving = probe.Moments.measure(*probe.readout(model, data, data.train[new]))
    return Transport(history, arriving)


def study(data, old, seed):
    new = 1 - old
    model = prefix(data, old, seed)
    lut = previous.mapping(data, (old, new))
    start = now()
    correction = fit_boundary(model, data, old, new)
    write_seconds = now() - start
    previous.expand(model, 10)
    original = model.fc.weight[:10].detach().clone()
    original_bias = model.fc.bias[:10].detach().clone()
    opt = torch.optim.Adam(model.parameters(), lr=base.LR)
    indices = torch.cat((data.decision[old], data.decision[new]))
    target = lut[data.y[indices]]
    rows = []
    for ep in range(15):
        start = now()
        correction.reset()
        handle = model.fc.register_forward_pre_hook(correction.observe)
        try:
            summary = previous.epoch(model, opt, data, new, lut, 10, ep)
        finally:
            handle.remove()
        seconds = now() - start
        assert correction.count == 4500 and summary["steps"] == 36
        x, raw = probe.readout(model, data, indices)
        scores, signal = correction.score(model.fc, x, raw)
        results = {k: accuracy(z, target, 10) for k, z in scores.items()}
        changes = sum(int((z[:, 10:].argmax(1) != raw[:, 10:].argmax(1)).sum())
                      for z in scores.values())
        rows.append(dict(accuracy=results, drift=float(correction.drift()),
                         old_signal=float(signal[:500].mean()), new_signal=float(signal[500:].mean()),
                         changed_within=changes, seconds=seconds))
    assert torch.equal(original, model.fc.weight[:10]) and torch.equal(original_bias, model.fc.bias[:10])
    file = OUT / f"{seed}-{old}.npz"
    with file.with_suffix(".part").open("wb") as stream:
        np.savez_compressed(stream, ids=indices.cpu().numpy(), y=target.cpu().numpy(),
                            **{k: z.cpu().numpy() for k, z in scores.items()})
    file.with_suffix(".part").replace(file)
    base.core.record(f"{seed}-{old}.json", dict(seed=seed, old=old, rows=rows, write_seconds=write_seconds,
                     initial_signal=float(correction.anchor), scale=float(correction.scale)))
    print(seed, old, results, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    seeds = [316100]
    if (OUT / "confirm.json").exists():
        seeds = json.loads((OUT / "confirm.json").read_text())["seeds"]
        assert seeds == list(range(316401, 316407))
    for seed in seeds:
        base.SEED = seed
        data = base.Images(tasks=10)
        for old in (0, 1):
            if not (OUT / f"{seed}-{old}.json").exists():
                study(data, old, seed)
