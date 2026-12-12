from pathlib import Path
import importlib.util

import torch
from torch.nn import functional as F
from risk import solve

OUT = Path.cwd()
spec = importlib.util.spec_from_file_location("transfer", OUT.parent/"cifar100_transfer_v35/run.py")
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)
base, previous, now = v.base, v.previous, v.now


class Ledger:
    def __init__(self):
        self.weight, self.bias = [], []

    def score(self, x, raw):
        a = x @ torch.stack(self.weight, 1) + torch.stack(self.bias)
        return (raw.reshape(len(x), -1, 10) + a[:, :, None]).flatten(1)

    def write(self, head, x, old_moments, name):
        w, b = torch.zeros_like(head.weight[0]), torch.zeros_like(head.bias[0])
        info = {}
        if self.weight and name != "raw":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                train = head(x).float()
            old = self.score(x, train[:, :-10])
            required = old.amax(1)-train[:, -10:].amax(1)
            mu, second = old_moments
            w, b, info = solve(mu, second-torch.outer(mu, mu), x, required,
                               1. if name == "weak" else 2., name=="bias")
            info["actual"] = float((x @ w + b > required).float().mean())
        self.weight.append(w)
        self.bias.append(b)
        return info


def train(data):
    model = base.model_init()
    lut = previous.mapping(data, range(10))
    records = {k: Ledger() for k in ("raw", "risk", "weak", "bias")}
    matrices = {k: [] for k in records}
    stages, moments = [], None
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
            xtrain, _ = v.retract(model, anchor, data, g, "half", checks)
        assert all(torch.equal(q[:g*10], old[k]) for k, q in model.fc.state_dict().items())
        del opt, anchor
        start = now()
        with torch.no_grad(), v.seq.live.runner.strict():
            details = {key: ledger.write(model.fc, xtrain, moments, key) for key, ledger in records.items()}
            xt = xtrain.double()
            fresh = (xt.mean(0), xt.T @ xt / len(xt))
            moments = tuple((a*g+b)/(g+1) for a, b in zip(moments, fresh)) if g else fresh
        seconds = now()-t
        stages.append(dict(train=seconds, write=now()-start, peak=torch.cuda.max_memory_allocated(),
                           details=details))
        x, raw, y = v.seq.read(model, data, range(g+1), lut, data.decision)
        for key, ledger in records.items():
            with v.seq.live.runner.strict():
                corrected = ledger.score(x, raw)
            matrices[key].append(v.stream.score(corrected, y))
        endpoints = {k: v.stream.metrics(m) for k, m in matrices.items()}
        base.core.record(f"{base.SEED}-half.json", dict(seed=base.SEED, arm="half", matrices=matrices,
                                                       stages=stages, endpoints=endpoints))
        print("stage", g+1, [(round(m["acc"],2), m["last"]) for m in endpoints.values()],
              round(seconds, 2), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    base.SEED = 316100
    train(base.Images(tasks=10))
