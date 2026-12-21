"""Same development trainer with the no-history control and first-task gate."""
import contextlib
import json
import os
from pathlib import Path
import sys
import time

directory = Path(__file__).resolve().parent
sys.path.insert(0, str(directory.parents[2]))
from matrix_trajectory_v228.plans import load, plan as config, resolve, validate


def run_one(wave, lane):
    validate()
    previous, row = resolve(wave, lane)
    full = load(previous / "results" / "run-0.json")
    assert full["rule"] == "Full" and full["job"] == config("pilot")["jobs"][0]
    assert full["gpu"] == 7 and len(full["stages"]) == 5
    assert load(directory / "plan.json") == dict(config("pilot"), rules=["Free"])
    import torch
    from class_ten_radius_v224.driver import build
    from matrix_trajectory_v228.trial import operator

    plan = json.loads((directory / "plan.json").read_text())
    i = row["row"]
    assert plan["devices"][i] == int(os.environ["DEVICE"]) == 7
    assert torch.cuda.device_count() == 1
    assert str(torch.cuda.get_device_properties(0).uuid).lower() == os.environ["CUDA_VISIBLE_DEVICES"].removeprefix("GPU-").lower()
    results = directory / "results"
    results.mkdir(exist_ok=True)
    dst = results / f"run-{i}.json"
    if dst.exists():
        raise FileExistsError(dst)
    os.environ["ROW"] = str(i)
    # Reuse the fixed trainer without changing v224's device-4-only entry.
    bench, base, loop, original = build(plan["reference"])
    start = time.monotonic()

    class Logged(operator(base)):
        def step(self):
            result = super().step()
            n = self.op.calls
            if n in (1, 10, 32, 1420) or n % 100 == 0:
                loop.progress("step", self.stage + 1, n, round(time.monotonic() - start, 2))
            return result

    loop.progress("start", i, torch.cuda.get_device_name(0), os.environ["DEVICE"])
    with open(os.devnull, "w") as silent, contextlib.redirect_stdout(silent):
        loop.configure("development")
        assert not torch.backends.cuda.matmul.allow_tf32
        bench.setup(loop, plan, original)
        loop.Matrix = Logged
        class Paired(loop.Run):
            def log(self, record, **kwargs):
                t = len(self.stages)
                super().log(record, **kwargs)
                if len(self.stages) == t:
                    return
                s, old = self.stages[-1], full["stages"][t]
                assert all(s[k] == old[k] for k in ("steps","lr","rates","draws","stored_groups"))
                loop.progress("scores", t+1, [g["hits"] for g in s["grid"]])
                if t == 0 and s["grid"] != old["grid"]:
                    raise RuntimeError("first task mismatch")
                assert s["optimizer_history"] == 0 and s["checks"]["blocks"] == 22
                assert all(p["mean"]["certified"] == 1 for p in s["checks"]["parts"])

        study = Paired(plan["jobs"][i], plan["rules"][i])
        study.plan = plan
        result = study.run()
    tmp = dst.with_suffix(".part")
    tmp.write_text(json.dumps(result, allow_nan=False) + "\n")
    tmp.replace(dst)
    loop.progress("done", i, round(result["elapsed"], 2))


if __name__ == "__main__":
    if os.environ.get("JOB") == "run":
        run_one(int(os.environ["WAVE"]), int(os.environ["LANE"]))
    else:
        info = validate()
        assert load(directory / "plan.json") == dict(config("pilot"), rules=["Free"])
        print(dict(info, rule="Free"))
