"""Run the shared development trainer. Only the optimizer is replaced."""
import contextlib
import json
import os
from pathlib import Path
import sys
import time

here = Path(__file__).resolve().parent
root = here.parent
sys.path.insert(0, str(root))
from matrix_trajectory_v228.plans import MATCH_KEYS, folder, load


def validate(directory):
    p = load(directory/"plan.json")
    ref = load(folder(221)/"plan.json")
    if not __debug__ or not p["frozen"] or not p["development_only"]:
        raise ValueError("development jobs only")
    assert p["reference"] == 221 and all(p[k] == ref[k] for k in MATCH_KEYS)
    assert (p["batch_size"], p["epochs"], p["batches"], p["tasks"]) == (128,50,36,10)
    assert len(p["rules"]) == len(p["parameters"]) == len(p["devices"]) == len(p["jobs"])
    for job, device in zip(p["jobs"],p["devices"],strict=True):
        assert job[:3] == [3,3,0] and job[-1] == 1 and device == 7
        assert job in ref["jobs"] or job[3] in p.get("additional_seeds",[])
    return p


def run(directory, i, make_optimizer):
    p = validate(directory)
    import torch
    from class_ten_radius_v224.driver import build
    assert int(os.environ["DEVICE"]) == p["devices"][i] == 7 and torch.cuda.device_count() == 1
    assert str(torch.cuda.get_device_properties(0).uuid).lower() == os.environ["CUDA_VISIBLE_DEVICES"].removeprefix("GPU-").lower()
    dst = directory/"results"/f"run-{i}.json"
    if dst.exists():
        raise FileExistsError(dst)
    bench, base, loop, original = build(p["reference"])
    start = time.monotonic()
    steps = p["epochs"]*p["batches"]
    opts = p["parameters"][i]

    class Schedule:
        def __init__(self, params, previous):
            self.opt = make_optimizer(params, lr=p["rate"], **opts)
            if previous is not None:
                self.opt.load_state_dict(previous)
            self.calls = 0

        def step(self, rate):
            for group in self.opt.param_groups:
                group["lr"] = rate
            self.opt.step(graph=p["graph"])
            self.calls += 1

        def finish(self):
            data = self.opt.finish_task()
            assert data["steps"] == data["min_steps"] == self.calls == steps
            return data

    class Active(base):
        def __init__(self, model, task, state, stage, book):
            super().__init__(model, task, state, stage, book)
            previous = getattr(state,"opt_state",None)
            assert (previous is None) == (stage == 0)
            self.op = Schedule(model.parameters(), previous)

        def finish(self):
            r = super().finish()
            self.state.opt_state = self.op.opt.state_dict()
            r.update(optimizer_history=r["checks"]["history_bytes"], continuity_only=False)
            return r

        def step(self):
            super().step()
            if self.op.calls in (1,32,100,900,steps):
                loop.progress("step", self.stage+1, self.op.calls, round(time.monotonic()-start,2))

    loop.progress("start", i, torch.cuda.get_device_name(0), os.environ["DEVICE"])
    with open(os.devnull,"w") as silent,contextlib.redirect_stdout(silent):
        loop.configure("development")
        assert not torch.backends.cuda.matmul.allow_tf32
        bench.setup(loop,p,original)
        loop.Matrix = Active

        class Study(loop.Run):
            def log(self, record, **kwargs):
                t = len(self.stages)
                super().log(record, **kwargs)
                if len(self.stages) > t:
                    grid = self.stages[-1]["grid"]
                    loop.progress("counts", i, t+1, [g["hits"] for g in grid], [g["within"] for g in grid])
                    k = p.get("first_task_pair",{}).get(str(i))
                    if t == 0 and k is not None:
                        prior = load(dst.parent/f"run-{k}.json")
                        assert prior["job"] == self.job and prior["stages"][0]["grid"] == grid

        study = Study(p["jobs"][i],p["rules"][i])
        study.plan = p
        result = study.run()
    result.update(parameters=opts,version=p["version"])
    tmp = dst.with_suffix(".part")
    tmp.write_text(json.dumps(result, allow_nan=False)+"\n")
    tmp.replace(dst)
    loop.progress("done",i,round(result["elapsed"],2))



if __name__=="__main__":
    if os.environ.get("JOB")=="run":
        from matrix_dual_v244.optimizer import DualMetric
        run(here,int(os.environ["ROW"]),DualMetric)
    else:
        print(len(validate(here)["jobs"]), "declared runs")
