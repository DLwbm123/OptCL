"""Joint evidence diagnostics over the shared response transfer trajectory."""
from pathlib import Path
import importlib.util
import json

import torch
from torch.nn import functional as F

OUT = Path.cwd()
spec = importlib.util.spec_from_file_location("transfer", OUT.parent/"cifar100_transfer_v35/run.py")
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)
base, previous, now = v.base, v.previous, v.now


def aligned(raw, evidence):
    # Use explicit two-level argmax to avoid FP32 cancellation in common score shifts.
    assert torch.isfinite(evidence).all()
    groups = raw.view(len(raw), -1, 10).double()
    maximum = groups.amax(2, keepdim=True)
    target = evidence.view_as(groups).amax(2, keepdim=True)
    out = (groups-maximum) + target
    assert torch.equal(out.argmax(2), groups.argmax(2))
    assert torch.equal(out.flatten(1).argmax(1)//10, evidence.argmax(1)//10)
    return out.flatten(1)


class Evidence:
    def __init__(self):
        self.plain, self.unit = v.FixedDiagnostics(), v.FixedDiagnostics()

    def add(self, x, y):
        self.plain.add(x, y)
        self.unit.add(F.normalize(x.double()), y)

    def predict(self, x, raw):
        first = self.plain.logits(x)["ridge"]
        second = self.unit.logits(F.normalize(x.double()))["ridge"]
        return dict(raw=raw, unit_align=aligned(raw, second), unit=second, align=aligned(raw, first), plain=first)


def train(data, seed, arm, evidence_type=Evidence):
    base.SEED = seed
    model = base.model_init()
    lut = previous.mapping(data, range(10))
    matrices, stages, evidence = {}, [], evidence_type()
    for g in range(10):
        torch.cuda.reset_peak_memory_stats()
        t = now()
        previous.expand(model, g*10)
        old = {k: q[:10*g].clone() for k, q in model.fc.state_dict().items()}
        anchor = [(p, p.detach().clone()) for n, p in model.named_parameters() if not n.startswith("fc.")]
        opt = torch.optim.Adam(model.parameters(), lr=base.LR)
        checks = []
        for ep in range(15):
            assert previous.epoch(model, opt, data, g, lut, g*10, ep)["steps"] == 36
            xtrain, _ = v.retract(model, anchor, data, g, arm, checks)
        assert all(torch.equal(q[:g*10], old[k]) for k, q in model.fc.state_dict().items())
        del opt, anchor
        evidence.add(xtrain, lut[data.y[data.train[g]]])
        seconds = now()-t
        stages.append(dict(train=seconds, peak=torch.cuda.max_memory_allocated()))
        x, raw, y = v.seq.read(model, data, range(g+1), lut, data.decision)
        outputs = evidence.predict(x, raw)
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
    for arm in ("half", "fixed"):
        path = OUT / f"{base.SEED}-{arm}.json"
        if not path.exists() or len(json.loads(path.read_text())["stages"]) < 10:
            train(data, base.SEED, arm)
