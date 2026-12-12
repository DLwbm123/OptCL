from pathlib import Path
import importlib.util
import sys
import json

import torch

OUT = Path.cwd()
sys.path.insert(0, str(OUT.parent))
from response_optimizer import ResponseStep, JointReadout

spec = importlib.util.spec_from_file_location("scalar", OUT.parent/"cifar100_innovation_v39/run.py")
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)
v, base, previous, now = s.v, s.base, s.previous, s.now


def train(data, arm, stride, scale):
    model = base.model_init()
    lut = previous.mapping(data, range(10))
    readout = JointReadout(512, 100, "cuda")
    matrices, stages = {}, []
    for g in range(10):
        torch.cuda.reset_peak_memory_stats()
        t = now()
        previous.expand(model, g*10)
        old = {k: q[:g*10].clone() for k, q in model.fc.state_dict().items()}
        ids = data.train[g]

        def capture():
            return v.probe.readout(model, data, ids)[0]

        controller = ResponseStep(model, capture(), 10)
        opt = torch.optim.Adam(model.parameters(), lr=base.LR)
        checks = []
        for ep in range(15):
            assert previous.epoch(model, opt, data, g, lut, g*10, ep)["steps"] == 36
            if (ep+1) % stride == 0:
                x, z = v.probe.readout(model, data, ids)
                with v.seq.live.runner.strict():
                    xtrain, log = controller.commit(x, z, capture, scale)
                checks.append(log)
        assert all(torch.equal(q[:g*10], old[k]) for k, q in model.fc.state_dict().items())
        del controller, opt
        readout.observe(xtrain, lut[data.y[ids]], (g+1)*10)
        seconds = now()-t
        stages.append(dict(train=seconds, peak=torch.cuda.max_memory_allocated(), checks=checks))
        x, raw, y = v.seq.read(model, data, range(g+1), lut, data.decision)
        for key, z in dict(raw=raw, unit=readout(x)).items():
            matrices.setdefault(key, []).append(v.stream.score(z, y))
        endpoints = {k: v.stream.metrics(m) for k, m in matrices.items()}
        base.core.record(f"{base.SEED}-{arm}.json",
                         dict(seed=base.SEED, arm=arm, stride=stride, scale=scale,
                              matrices=matrices, stages=stages, endpoints=endpoints))
        print(arm, g+1, [round(m["acc"],2) for m in endpoints.values()],
              round(seconds, 2), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    base.SEED = 316100
    data = base.Images(tasks=10)
    for arm, stride, scale in (("epoch", 1, 1), ("scaled", 3, 3), ("naive", 3, 1)):
        path = OUT/f"{base.SEED}-{arm}.json"
        if not path.exists() or len(json.loads(path.read_text())["stages"]) < 10:
            train(data, arm, stride, scale)
