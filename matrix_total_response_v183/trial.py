"""Complete masked streams. Record directional and length-only controls separately."""
from pathlib import Path
import contextlib
import importlib.util
import json
import os
import sys
import torch

here = Path(__file__).resolve().parent
older = here.parent/"matrix_exposure_v182"
sys.path.insert(0, str(older))
spec = importlib.util.spec_from_file_location("previous", older/"trial.py")
prev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prev)
from lifetime import pool, factor, length_only
from exposure import observe, fit
from shared import Matrix as Base, loop, original


class Length(prev.Operator):
    def direction(self, g, b):
        return length_only(g, b, self.metric)


class Matrix(Base):
    def __init__(self, model, task, state, stage, book):
        super().__init__(model, task, state, stage, book)
        self.rule = state.rule
        self.plan = state.plan
        self.history = getattr(state, "past", None)
        self.parameters = prev.shared(model, self.private)
        self.constraints = []
        if stage:
            assert self.history is not None
            if self.rule == "pooled":
                pairs = [factor(h, stage, self.plan["radius"]) for h in self.history]
                self.constraints = [stats for b, stats in pairs]
                factors = [b for b, stats in pairs]
            else:
                factors = self.history
            op = Length if self.rule == "length" else prev.Operator
            self.op = op(self.net, stage, self.plan, dict(zip(self.parameters, factors, strict=True)))
        else:
            assert self.history is None

    @torch.no_grad()
    def finish(self):
        data = super().finish()
        records = []
        if self.stage:
            ratio, energy, progress = (self.op.scale/self.op.calls).tolist()
            assert 0 < ratio <= 1.00001 and energy > 0 and progress >= 0
            data["checks"].update(weight_ratio=ratio, mean_cost=energy, mean_work=progress)
        if self.stage + 1 < self.state.task.n_chunks:
            seed = 112487 + 13*self.state.job[3]+self.stage
            cfg = self.plan.copy()
            if self.rule == "tight":
                cfg["radius"] /= cfg["lifetime"]
            f = pool if self.rule == "pooled" else fit
            self.state.past, records = observe(self.model, self.parameters,
                    self.state.task._train_datasets[self.stage], seed, cfg, self.history, f)
            data["optimizer_history"] = sum(b.nbytes for b in self.state.past)
        data.update(exposure=records, constraints=self.constraints)
        return data


def run():
    plan = json.loads((here/"plan.json").read_text())
    i = int(os.environ["ROW"])
    job = plan["jobs"][i]
    rule = plan["rules"][i]
    assert plan["frozen"] and plan["source"] == json.loads((original/"plan.json").read_text())["source"]
    assert job[0] == 2 and rule in ("length","pooled","tight") and plan["radius"] == .03
    assert plan["lifetime"] == 9 and plan["target"] == .0002
    assert int(os.environ["DEVICE"]) == plan["devices"][i] == 4
    dst = here/"results"/f"run-{i}.json"
    assert not dst.exists()
    loop.progress("start", i)
    with open(os.devnull,"w") as silent, contextlib.redirect_stdout(silent):
        loop.configure("development")
        assert not torch.backends.cuda.matmul.allow_tf32
        loop.Matrix = Matrix
        prev.setup(loop, plan, original)
        state = loop.Run(job, rule)
        state.plan = plan
        result = state.run()
    tmp = dst.with_suffix(".part")
    tmp.write_text(json.dumps(result, allow_nan=False)+"\n")
    tmp.replace(dst)
    loop.progress("done", i, round(result["elapsed"],2))


if __name__ == "__main__":
    run()
