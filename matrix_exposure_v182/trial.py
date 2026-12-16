"""Two training-only follow-ups, sharing all original splits and masks."""
import contextlib
import json
import math
import os
from pathlib import Path
import sys
import torch
from exposure import observe, transform

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/"hundred_development_v181"))
from development import setup
sys.path.insert(0, str(here.parent/"cifar_transfer_v180"))
from shared import Matrix as Base, Spectral, loop, original
from geometry import inner


def shared(net, use_mask):
    base = net.backbone if use_mask else net
    return [p for p in base.parameters() if p.ndim > 1]


class Operator(Spectral):
    def __init__(self, model, stage, plan, factors):
        super().__init__(model, stage, plan)
        self.factors = []
        for ps in self.groups:
            assert all(p.shape == ps[0].shape for p in ps)
            if ps[0] not in factors:
                assert all(p not in factors for p in ps)
                self.factors.append(None)
            else:
                self.factors.append(torch.stack([factors[p] for p in ps]))
        self.scale = self.total.new_zeros(3)

    def direction(self, g, factor):
        return transform(g, factor, self.metric)

    def kernel(self):
        values = []
        changes = []
        for ps, factor in zip(self.groups, self.factors, strict=True):
            w = torch.stack([p.reshape(p.size(0), -1) for p in ps])
            g = torch.stack([p.grad.reshape(p.size(0), -1) for p in ps])
            radius = self.rate/self.plan["rate"]*self.plan["target"]*math.sqrt(w.size(-2)*w.size(-1))
            unit = self.direction(g, factor)
            y = w-radius*unit
            for p, out in zip(ps, y.unbind(0), strict=True):
                p.copy_(out.view_as(p))
            dx = y-w
            cost = inner(dx, dx)
            work = -inner(dx, g)
            values.append(torch.cat((cost, inner(g,g), work), dim=-1).reshape(-1,3))
            if factor is not None:
                changes.append(torch.cat((inner(unit, unit).sqrt(), cost, work), dim=-1).reshape(-1,3))
        for p in self.vectors:
            p.add_(p.grad*self.vector_rate)
        d, g, w = torch.cat(values).double().sum(0).unbind()
        cosine = w/(d*g).clamp_min(1e-48).sqrt()
        summary = torch.stack([d.sqrt(), cosine, cosine, (g>0).double(), (w<0).double(), w, w])
        self.total.add_(summary)
        self.peak.copy_(torch.maximum(self.peak,summary))
        self.scale.add_(torch.cat(changes).double().mean(0))


class Matrix(Base):
    def __init__(self, model, task, state, stage, book):
        super().__init__(model, task, state, stage, book)
        self.active = state.rule == "response"
        self.history = getattr(state, "past", None)
        self.parameters = shared(model, self.private)
        if self.active and stage:
            assert self.history is not None
            factors = dict(zip(self.parameters, self.history, strict=True))
            self.op = Operator(self.net, stage, state.plan, factors)
        else:
            assert self.history is None

    @torch.no_grad()
    def finish(self):
        data = super().finish()
        log = []
        if self.active and self.stage:
            ratio, energy, progress = (self.op.scale/self.op.calls).tolist()
            assert 0 < ratio <= 1.00001 and energy > 0 and progress >= 0
            data["checks"].update(weight_ratio=ratio, mean_cost=energy, mean_work=progress)
        if self.active and self.stage+1 < self.state.task.n_chunks:
            seed = 112487 + 13*self.state.job[3]+self.stage
            self.state.past, log = observe(self.model, self.parameters,
                                           self.state.task._train_datasets[self.stage], seed,
                                           self.state.plan, self.history)
            data["optimizer_history"] = sum(b.nbytes for b in self.state.past)
        data["exposure"] = log
        return data


def execute():
    plan = json.loads((here/"plan.json").read_text())
    i = int(os.environ["ROW"])
    job = plan["jobs"][i]
    rule = plan["rules"][i]
    plan["target"] = plan["candidates"][rule]
    assert plan["frozen"] and plan["source"] == json.loads((original/"plan.json").read_text())["source"]
    assert job[0] == 2 and rule in ("matched", "response") and plan["radius"] == .03
    assert int(os.environ["DEVICE"]) == plan["devices"][i] == 4
    dst = here/"results"/f"run-{i}.json"
    assert not dst.exists()
    loop.progress("start", i)
    with open(os.devnull,"w") as silent, contextlib.redirect_stdout(silent):
        loop.configure("development")
        assert not torch.backends.cuda.matmul.allow_tf32
        loop.Matrix = Matrix
        setup(loop, plan, original)
        run = loop.Run(job, rule)
        run.plan = plan
        result = run.run()
    tmp = dst.with_suffix(".part")
    tmp.write_text(json.dumps(result, allow_nan=False)+"\n")
    tmp.replace(dst)
    loop.progress("done", i, round(result["elapsed"],2))


if __name__ == "__main__":
    execute()
