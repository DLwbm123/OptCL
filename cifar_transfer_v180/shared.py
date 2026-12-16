"""Protocol adapter around the unchanged fixed-amplitude matrix kernel."""
import contextlib
from collections import defaultdict
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import torch

here = Path(__file__).resolve().parent
original = here.parent / "visual_benchmark_v170"
sys.path.insert(0, str(here.parent / "matrix_velocity_v175"))
from velocity import Velocity, Metric, batch, flat, cubic, size
sys.path.insert(0, str(original))
spec = importlib.util.spec_from_file_location("training", original / "trial.py")
loop = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loop)
from bridge import Current


class Spectral(Velocity):
    """Supply variable shapes and schedule lengths. Use Velocity.kernel and step verbatim."""
    @torch.no_grad()
    def __init__(self, model, stage, plan):
        self.rule = "rms"
        self.model, self.plan = model, plan
        self.rate = plan["rate"]
        self.calls = 0
        self.graph = None
        groups = defaultdict(list)
        self.vectors = []
        for p in model.parameters():
            if p.ndim == 1:
                self.vectors.append(p)
            else:
                assert p.ndim in (2, 4)
                assert flat(p).data_ptr() == p.data_ptr()
                groups[tuple(flat(p).shape)].append(p)
        self.groups = list(groups.values())
        x = self.groups[0][0]
        self.metric = Metric(x.device, x.dtype)
        self.vector_rate = -self.rate*cubic(x.new_ones(()))*(.25 if stage else 1.)
        self.acc = []
        self.total = x.new_zeros(7, dtype=torch.float64)
        self.peak = self.total.clone()
        self.early = self.total.clone()
        self.entry = size(self.groups)

    @torch.no_grad()
    def finish(self):
        self.graph = None
        keys = ("norm", "gradient_cos", "driver_cos", "alignment", "uphill", "gradient_work", "driver_work")
        def read(row):
            d = dict(zip(keys, row.tolist(), strict=True))
            assert all(math.isfinite(x) for x in d.values())
            return d
        check = dict(steps=self.calls, blocks=sum(map(len, self.groups)),
                     early=read(self.early), mean=read(self.total/self.calls), peak=read(self.peak))
        assert check["mean"]["gradient_work"] > 0 and check["mean"]["uphill"] == 0
        return check


@torch.no_grad()
def audit(model):
    return torch.stack([p.norm() for p in model.parameters() if p.ndim > 1])


class Matrix:
    def __init__(self, model, task, state, stage, book):
        self.state, self.model, self.stage = state, model, stage
        self.private = state.job[0] == 2
        assert book is None if stage == 0 else torch.equal(book, audit(model))
        self.param_groups = [dict(params=list(model.parameters()), lr=state.plan["rate"])]
        self.net = Current(model, state.info["sequence"][stage]) if self.private else model
        self.op = Spectral(self.net, stage, state.plan)
        self.best, self.best_step = float("inf"), 0
        self.saved = None
        self.rates = []
        if self.private:
            self.off = torch.ones(100, device="cuda", dtype=torch.bool)
            self.off[self.net.rows] = False
            self.untouched = [p.detach()[self.off].clone() for p in self.net.source]

    def zero_grad(self):
        self.model.zero_grad(set_to_none=False)

    @torch.no_grad()
    def step(self):
        rate = float(self.param_groups[0]["lr"])
        assert 0 < rate <= self.state.plan["rate"]
        if not self.rates or rate != self.rates[-1][1]:
            self.rates.append([self.op.calls, rate])
        if self.private:
            self.net.gather()
        self.op.step(rate)
        if self.private:
            self.net.write()

    @torch.no_grad()
    def validation(self, loss):
        assert self.private and math.isfinite(loss)
        if loss < self.best:
            self.best = loss
            self.best_step = self.op.calls
            self.saved = [p.detach().clone() for p in self.model.parameters()]

    @torch.no_grad()
    def finish(self):
        if self.private:
            assert self.saved is not None and self.best_step == self.state.best_epoch*self.state.batches
            assert all(torch.equal(x, y) for x, y in zip(self.saved, self.model.parameters(), strict=True))
            assert all(torch.equal(p[self.off], q) for p, q in zip(self.net.source, self.untouched, strict=True))
            self.saved = None
            self.net.read()
        check = self.op.finish()
        assert check["blocks"] == (6 if self.private else 22)
        self.state.bank = audit(self.model)
        # The outer harness expects a nonempty audit record. None of it enters the kernel.
        return dict(checks=check, selected_step=self.best_step or self.op.calls,
                    lr=self.rates, history=self.state.bank.nbytes, optimizer_history=0,
                    private_restore=self.private, continuity_only=True)


def execute(folder, setup=None):
    plan = json.loads((folder/"plan.json").read_text())
    i = int(os.environ["ROW"])
    job = plan["jobs"][i]
    assert plan["frozen"] and plan["source"] == json.loads((original/"plan.json").read_text())["source"]
    assert plan["rate"] == .1 and plan["target"] == .0002
    assert int(os.environ["DEVICE"]) == plan["devices"][i] and job[0] in (1, 2, 3)
    dst = folder/"results"/f"run-{i}.json"
    assert not dst.exists()
    loop.progress("start", i)
    with open(os.devnull, "w") as silent, contextlib.redirect_stdout(silent):
        loop.configure("development")
        assert not torch.backends.cuda.matmul.allow_tf32
        loop.Matrix = Matrix
        if setup is not None:
            setup(loop, plan, original)
        else:
            init = loop.init
            def existing(job, logger):
                cfg, module, runner = init(job, logger)
                module.DATA_DIR = str(original/"data")
                return cfg, module, runner
            loop.init = existing
        run = loop.Run(job, "rms" if job[-1] else "reference")
        run.plan = plan
        result = run.run()
    tmp = dst.with_suffix(".part")
    tmp.write_text(json.dumps(result, allow_nan=False)+"\n")
    tmp.replace(dst)
    loop.progress("done", i, round(result["elapsed"], 2))
