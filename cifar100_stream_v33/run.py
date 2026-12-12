"""Full-sequence development check of the classwise correction and score control."""
import importlib.util
from pathlib import Path
import json
from statistics import mean

import torch

OUT = Path.cwd()
spec = importlib.util.spec_from_file_location("live", OUT.parent / "cifar100_classwise_v32/run.py")
live = importlib.util.module_from_spec(spec)
spec.loader.exec_module(live)
runner = live.runner
probe, base, previous = runner.probe, live.base, runner.previous
now = live.now


def metrics(matrix):
    scores = [[x["seen"] for x in row] for row in matrix]
    n = len(scores)
    diag = [row[-1] for row in scores]
    drops = [max(row[j] for row in scores[j:]) - scores[-1][j] for j in range(n-1)]
    return dict(acc=mean(scores[-1]), aaa=mean(mean(row) for row in scores),
                af=mean(drops) if drops else 0., plasticity=mean(diag),
                last=diag[-1], old=mean(scores[-1][:-1]) if n > 1 else None,
                within=mean(x["within"] for x in matrix[-1]),
                cross=mean(x["cross"] for x in matrix[-1]))


def score(logits, y):
    assert logits.shape[1] % 10 == 0 and torch.isfinite(logits).all()
    width = logits.shape[1] // 10
    assert len(y) % width == 0
    pred = logits.argmax(-1)
    task = y // 10
    local = logits.reshape(len(y), width, 10)[torch.arange(len(y), device=y.device), task].argmax(-1)
    counts = torch.stack((pred == y, local == y % 10, pred // 10 != task), -1)
    assert torch.equal(task.reshape(width, -1)[:, 0:1].expand(width, len(y)//width), task.reshape(width, -1))
    return [dict(zip(("seen", "within", "cross"), [100 * v / (len(y)//width) for v in row]))
            for row in counts.reshape(width, -1, 3).sum(1).tolist()]


def merge(old, add):
    if old is None:
        return add
    out = {}
    for layer, previous_basis in old.items():
        joint = torch.cat((previous_basis, add[layer]), dim=1)
        u, s, _ = torch.linalg.svd(joint, full_matrices=False)
        u = u * (s > 1e-6 * s[0])[None, :]
        if u.shape[1] < joint.shape[1]:
            u = torch.nn.functional.pad(u, (0, joint.shape[1] - u.shape[1]))
        out[layer] = u.contiguous()
    return out


class Offset:
    def __init__(self):
        self.w, self.b = [], []
        self.history = None
        self.buffer = []

    def add(self, moments):
        n = len(self.w) - 1
        if n == 0:
            self.history = moments
            return
        self.history = probe.Moments(*[(getattr(self.history, k)*n + getattr(moments, k))/(n+1)
                                      for k in ("mean", "second", "scale")])

    def begin(self, model, data, group):
        if group == 0:
            return
        new = probe.Moments.measure(*probe.readout(model, data, data.train[group]))
        direction, intercept = probe.fit(self.history, new)
        head = model.fc
        self.slope = (head.weight[:-10].mean(0) + torch.stack(self.w).mean(0)
                      + self.history.scale.float() * direction)
        self.intercept = (head.bias[:-10].mean() + torch.stack(self.b).mean()
                          + self.history.scale.float() * intercept)
        self.prev_w, self.prev_b = torch.stack(self.w, 1), torch.stack(self.b)

    def shift(self, head):
        return self.slope - head.weight[-10:].mean(0), self.intercept - head.bias[-10:].mean()

    @torch.no_grad()
    def collect(self, head, inputs, output):
        with torch.autocast("cuda", enabled=False):
            x = inputs[0].float()
            old = output[:, :-10].float().view(len(x), -1, 10).amax(2) + x @ self.prev_w + self.prev_b
            gap = output[:, -10:].float().amax(1) - old.amax(1)
            w, b = self.shift(head)
            self.buffer.append(torch.stack((gap, gap + (x @ w + b)), 1))

    def commit(self, head):
        if not self.w:
            w, b = torch.zeros_like(head.weight[0]), torch.zeros_like(head.bias[0])
        else:
            w, b = self.shift(head)
            cols = torch.cat(self.buffer).double()
            assert len(cols) == 4500
            s, m = torch.std_mean(cols, dim=0, correction=0)
            b = b + torch.where(s.min() < 1e-6, m[0]-m[1], m[0]*s[1]/s[0].clamp_min(1e-6)-m[1]).float()
            self.buffer.clear()
        self.w.append(w)
        self.b.append(b)

    def apply(self, x, raw):
        shifts = x @ torch.stack(self.w, 1) + torch.stack(self.b)
        return (raw.view(len(x), -1, 10) + shifts.unsqueeze(2)).flatten(1)


def run(data, seed, arm):
    base.SEED = seed
    model = base.model_init()
    lut = previous.mapping(data, range(10))
    policy = Offset()
    past = None
    matrices = {"raw": [], "standard": []}
    stages = []
    for group in range(10):
        start = now()
        torch.cuda.reset_peak_memory_stats()
        known = 10 * group
        previous.expand(model, known)
        ref = {k: v[:known].clone() for k, v in model.fc.state_dict().items()}
        with torch.no_grad():
            policy.begin(model, data, group)
        batch = live.Batch(data, group)
        operators = [live.LiveBasis(layer, a, batch) for layer, a in past.items()] if past else []
        past = None
        opt = live.Step(model, operators, None, True)
        hooks = [op.layer.register_forward_pre_hook(op.observe) for op in operators]
        write = now() - start
        start = now()
        for ep in range(15):
            handle = model.fc.register_forward_hook(policy.collect) if ep == 14 and group else None
            try:
                stats = previous.epoch(model, opt, batch, group, lut, known, ep)
                assert stats["steps"] == 36
            finally:
                if handle:
                    handle.remove()
        seconds = now() - start
        for hook in hooks:
            hook.remove()
        assert all(torch.equal(v[:known], ref[k]) for k, v in model.fc.state_dict().items())
        peak = torch.cuda.max_memory_allocated()
        extra = sum(op.nbytes for op in operators)
        checks = opt.checks
        old = {op.layer: op.old.double() for op in operators} or None
        del opt, operators, hooks
        start = now()
        with torch.no_grad():
            policy.commit(model.fc)
            if group < 9:
                if arm == "live":
                    summary, new = runner.measure(model, data, group, probe.readout, probe.Moments)
                    past = merge(old, new)
                    del new
                else:
                    summary = probe.Moments.measure(*probe.readout(model, data, data.train[group]))
                policy.add(summary)
                del summary
        del old
        write += now() - start
        ids = torch.cat(data.decision[:group+1])
        x, raw = probe.readout(model, data, ids)
        corrected = policy.apply(x, raw)
        y = lut[data.y[ids]]
        for head, z in zip(matrices, [raw, corrected]):
            matrices[head].append(score(z, y))
        stages.append(dict(stage=group+1, train=seconds, write=write, peak=peak,
                           additional_basis=extra, checks=checks))
        endpoints = {k: metrics(m) for k, m in matrices.items()}
        base.core.record(f"{seed}-{arm}.json", dict(seed=seed, arm=arm, matrices=matrices,
                                                     stages=stages, endpoints=endpoints))
        print(seed, arm, group+1, [round(m["acc"], 2) for m in endpoints.values()],
              round(seconds, 2), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    base.SEED = 316100
    data = base.Images(tasks=10)
    for arm in ("adam", "live"):
        path = OUT / f"{base.SEED}-{arm}.json"
        if not path.exists() or len(json.loads(path.read_text())["stages"]) < 10:
            run(data, base.SEED, arm)
