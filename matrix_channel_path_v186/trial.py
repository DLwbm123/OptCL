"""Full shared-output training streams with the same input rule for every layer."""
import contextlib
import json
from pathlib import Path
import os
import torch
from channel_path import Matrix, Study
from development import setup
from shared import original, loop

here = Path(__file__).resolve().parent


def execute():
    plan = json.loads((here/"plan.json").read_text())
    i = int(os.environ["ROW"])
    job = plan["jobs"][i]
    rule = plan["rules"][i]
    assert plan["frozen"] and plan["source"] == json.loads((original/"plan.json").read_text())["source"]
    assert job[0] == 3 and job[1] == 3 and job[-1] == 1
    assert plan["radius"] == .03 and plan["target"] == .0002
    assert int(os.environ["DEVICE"]) == plan["devices"][i] == 4
    dst = here/"results"/f"run-{i}.json"
    assert not dst.exists()
    loop.progress("start", i)
    with open(os.devnull, "w") as silent, contextlib.redirect_stdout(silent):
        loop.configure("development")
        assert not torch.backends.cuda.matmul.allow_tf32
        loop.Matrix = Matrix
        setup(loop, plan, original)
        state = Study(job, rule)
        state.plan = plan
        result = state.run()
    tmp = dst.with_suffix(".part")
    tmp.write_text(json.dumps(result, allow_nan=False)+"\n")
    tmp.replace(dst)
    loop.progress("done", i, round(result["elapsed"],2))


if __name__ == "__main__":
    execute()
