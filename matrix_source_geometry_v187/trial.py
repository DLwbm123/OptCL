"""Full shared-output training streams with two measured gradient sources."""
import contextlib
import json
from pathlib import Path
import os
import torch
import sys
from sources import Matrix, Study, install, root
sys.path.insert(0,str(root/'hundred_development_v181'))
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
    assert plan["target"] == .0002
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
        install(state)
        result = state.run()
    tmp = dst.with_suffix(".part")
    tmp.write_text(json.dumps(result, allow_nan=False)+"\n")
    tmp.replace(dst)
    loop.progress("done", i, round(result["elapsed"],2))


if __name__ == "__main__":
    execute()
