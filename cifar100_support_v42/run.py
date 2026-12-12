from pathlib import Path
import importlib.util
import json
import torch
from torch.nn import functional as F

from control import Controller, Moments, center, historical_rows

OUT = Path.cwd()
spec = importlib.util.spec_from_file_location("scalar", OUT.parent/"cifar100_innovation_v39/run.py")
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)
v, base, previous, now = s.v, s.base, s.previous, s.now


@torch.no_grad()
def step(model, data, g, origin, controller, memory, arm, held=None):
    ids = data.train[g]
    x, z = v.probe.readout(model, data, ids)
    with v.seq.live.runner.strict():
        a, report = controller.decide(x, model.fc.weight, memory, arm)
        if held is not None:
            t = now()
            probe_ids, past = held
            actual, _ = v.probe.readout(model, data, probe_ids)
            effect = (actual-past) @ historical_rows(model.fc.weight[:-10]).T
            report["observed"] = float(effect.double().square().sum()*len(ids)/(g*len(probe_ids)))
            report["probe_seconds"] = now()-t
        for p, p0 in origin:
            p.lerp_(p0, 1.-a)
        after, _ = v.probe.readout(model, data, ids)
        target = center(z[:, -10:])
        w, b = v.fit(after, target)
        model.fc.weight[-10:].copy_(w)
        model.fc.bias[-10:].copy_(b)
        report["fit"] = float((target-F.linear(after, w, b)).norm()/target.norm().clamp_min(1e-8))
    return after, report


def train(data, arm):
    model = base.model_init()
    lut = previous.mapping(data, range(10))
    direct = s.Integrate()
    memory = Moments()
    matrices, stages = {}, []
    for g in range(10):
        torch.cuda.reset_peak_memory_stats()
        previous.expand(model, g*10)
        immutable = {k: q[:g*10].clone() for k, q in model.fc.state_dict().items()}
        held, probe_time = None, 0.
        if g:
            t = now()
            probe_ids = torch.cat(data.decision[:g])
            held = probe_ids, v.probe.readout(model, data, probe_ids)[0]
            probe_time = now()-t
        t = now()
        origin = [(p,p.detach().clone()) for n,p in model.named_parameters() if not n.startswith("fc.")]
        controller = Controller(v.probe.readout(model, data, data.train[g])[0])
        opt = torch.optim.Adam(model.parameters(), lr=base.LR)
        checks = []
        for ep in range(15):
            assert previous.epoch(model, opt, data, g, lut, g*10, ep)["steps"] == 36
            xtrain, log = step(model, data, g, origin, controller, memory, arm, held if ep==14 else None)
            checks.append(log)
        assert all(torch.equal(q[:g*10], immutable[k]) for k, q in model.fc.state_dict().items())
        del origin, opt, controller, held
        memory.add(xtrain)
        features = F.normalize(xtrain.double())
        direct.add(features, features, lut[data.y[data.train[g]]])
        probe_end = checks[-1].get("probe_seconds", 0.)
        seconds = now()-t-probe_end
        stages.append(dict(train=seconds, probe=probe_time+probe_end,
                           peak=torch.cuda.max_memory_allocated(), checks=checks))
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
    for arm in ("local", "support", "isotropic"):
        path = OUT / f"{base.SEED}-{arm}.json"
        if not path.exists() or len(json.loads(path.read_text())["stages"]) < 10:
            train(data, arm)
