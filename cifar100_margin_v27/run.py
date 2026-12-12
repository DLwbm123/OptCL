"""Score a common-row correction with offsets learned from online margin moments."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

OUT = Path.cwd()
source = OUT.parent / "cifar100_transport_v26/run.py"
spec = importlib.util.spec_from_file_location("transport", source)
transport = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transport)
previous = transport.previous
probe = transport.probe
base = previous.base
now = transport.now


class Margin:
    def __init__(self, correction):
        self.correction = correction
        self.batches = []

    @torch.no_grad()
    def shift(self, head, features):
        slope, bias = probe.match_means(head)
        c = self.correction
        return features @ (slope + c.scale * c.slope) + (bias + c.scale * c.bias)

    @torch.no_grad()
    def observe(self, head, inputs, logits):
        with torch.autocast("cuda", enabled=False):
            raw = logits.float()
            gap = raw[:, -10:].amax(1) - raw[:, :-10].amax(1)
            fixed = gap + self.shift(head, inputs[0].float())
            self.batches.append(torch.stack((gap, fixed), dim=1))

    def offsets(self):
        observed = torch.cat(self.batches).double()
        self.batches.clear()
        s, m = torch.std_mean(observed, dim=0, correction=0)
        matching = m[0] - m[1]
        standard = torch.where(s.min() < 1e-6, matching, m[0] * s[1] / s[0].clamp_min(1e-6) - m[1])
        info = dict(count=len(observed), mean=m.tolist(), std=s.tolist(), shift=float(standard))
        return {"fixed": 0., "mean": matching.float(), "standard": standard.float()}, info


def study(data, old, seed, controller=Margin):
    new = 1 - old
    model = transport.prefix(data, old, seed)
    lut = previous.mapping(data, (old, new))
    start = now()
    policy = controller(transport.fit_boundary(model, data, old, new))
    write_seconds = now() - start
    previous.expand(model, 10)
    original = {key: value[:10].clone() for key, value in model.fc.state_dict().items()}
    opt = torch.optim.Adam(model.parameters(), lr=base.LR)
    indices = torch.cat((data.decision[old], data.decision[new]))
    target = lut[data.y[indices]]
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
        correction = policy.shift(model.fc, x)
        scores = {"raw": raw}
        for key, offset in offsets.items():
            z = raw.clone()
            z[:, 10:] += (correction + offset)[:, None]
            scores[key] = z
        results = {k: transport.accuracy(z, target, 10) for k, z in scores.items()}
        changes = sum(int((z[:, 10:].argmax(1) != raw[:, 10:].argmax(1)).sum())
                      for z in scores.values())
        rows.append(dict(accuracy=results, online=info, changed_within=changes, seconds=seconds))
    assert all(torch.equal(value[:10], original[key]) for key, value in model.fc.state_dict().items())
    file = OUT / f"{seed}-{old}.npz"
    with file.with_suffix(".part").open("wb") as stream:
        np.savez_compressed(stream, ids=indices.cpu().numpy(), y=target.cpu().numpy(),
                            **{k: z.cpu().numpy() for k, z in scores.items()})
    file.with_suffix(".part").replace(file)
    base.core.record(f"{seed}-{old}.json", dict(seed=seed, old=old, rows=rows, write_seconds=write_seconds))
    print(seed, old, results, flush=True)


def main(controller=Margin):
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
                study(data, old, seed, controller)


if __name__ == "__main__":
    main()
