"""Offline, retention-matched controls for the adaptive update."""
from pathlib import Path
import importlib.util
import json
import numpy as np
import torch
from torch.nn import functional as F

OUT = Path.cwd()
SOURCE = OUT.parent / "cifar100_innovation_v39"
spec = importlib.util.spec_from_file_location("scalar", SOURCE/"run.py")
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)
v, base, previous, now = s.v, s.base, s.previous, s.now


def schedules():
    path = SOURCE / "316100-adaptive.json"
    if not path.is_file():
        path = SOURCE / "results" / path.name
    data = json.loads(path.read_text())
    a = np.asarray([z["checks"] for z in data["stages"]])[:, :, 1]
    assert a.shape == (10,15) and np.isclose(a.mean(), .3694532383472072)
    return dict(constant=np.full_like(a, a.mean()), profile=np.tile(a.mean(0),(10,1)), reverse=a[:, ::-1])


@torch.no_grad()
def transfer(model, anchor, data, g, a):
    _, raw = v.probe.readout(model, data, data.train[g])
    for p, p0 in anchor:
        p.lerp_(p0, 1.-float(a))
    x, _ = v.probe.readout(model, data, data.train[g])
    w, b = v.fit(x, s.contrast(raw[:, -10:]))
    model.fc.weight[-10:].copy_(w)
    model.fc.bias[-10:].copy_(b)
    return x


def train(data, arm, plan):
    model = base.model_init()
    lut = previous.mapping(data, range(10))
    direct = s.Integrate()
    stages, matrices = [], {}
    for g, schedule in enumerate(plan):
        torch.cuda.reset_peak_memory_stats()
        t = now()
        previous.expand(model, g*10)
        old = {k: q[:10*g].clone() for k, q in model.fc.state_dict().items()}
        anchor = [(p, p.detach().clone()) for n, p in model.named_parameters() if not n.startswith("fc.")]
        opt = torch.optim.Adam(model.parameters(), lr=base.LR)
        for ep, a in enumerate(schedule):
            assert previous.epoch(model, opt, data, g, lut, g*10, ep)["steps"] == 36
            with v.seq.live.runner.strict():
                xtrain = transfer(model, anchor, data, g, a)
        assert all(torch.equal(q[:g*10], old[k]) for k, q in model.fc.state_dict().items())
        del opt, anchor
        end = F.normalize(xtrain.double())
        direct.add(end, end, lut[data.y[data.train[g]]])
        seconds = now()-t
        stages.append(dict(train=seconds, peak=torch.cuda.max_memory_allocated(), schedule=schedule.tolist()))
        x, raw, y = v.seq.read(model, data, range(g+1), lut, data.decision)
        z = direct.score(F.normalize(x.double()))
        for key, value in dict(raw=raw, unit=z, align=s.joint.aligned(raw,z)).items():
            matrices.setdefault(key, []).append(v.stream.score(value, y))
        endpoints = {k: v.stream.metrics(m) for k, m in matrices.items()}
        base.core.record(f"{base.SEED}-{arm}.json", dict(seed=base.SEED, arm=arm, matrices=matrices,
                                                          stages=stages, endpoints=endpoints))
        print(arm, g+1, [round(m["acc"],2) for m in endpoints.values()],
              round(seconds, 2), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    base.SEED = 316100
    data = base.Images(tasks=10)
    for arm, plan in schedules().items():
        path = OUT / f"{base.SEED}-{arm}.json"
        if not path.exists() or len(json.loads(path.read_text())["stages"]) < 10:
            train(data, arm, plan)
