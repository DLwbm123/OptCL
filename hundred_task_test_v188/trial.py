"""Locked transfer to the original author loader. No development split is installed."""
import contextlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import torch

here = Path(__file__).resolve().parent
previous = here.parent/"matrix_signed_response_v185"
sys.path.insert(0, str(previous))
spec = importlib.util.spec_from_file_location("chosen", previous/"trial.py")
chosen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chosen)
from shared import loop, original


def run():
    plan = json.loads((here/"plan.json").read_text())
    locked = json.loads((previous/"plan.json").read_text())
    selection = json.loads((previous/"results"/"decision.json").read_text())
    i = int(os.environ["ROW"])
    job, rule = plan["jobs"][i], plan["rules"][i]
    assert selection["selection"] == rule == "reset"
    assert plan["frozen"] and plan["source"] == json.loads((original/"plan.json").read_text())["source"]
    assert all(plan[k]==v for k,v in locked.items() if k in plan and k not in
               ("jobs","devices","queue","start","seconds","rules","min_wins","ap_gain","candidates"))
    assert plan["target"] == .0002 and int(os.environ["DEVICE"]) == plan["devices"][i] == 4
    assert job[0] == 2 and job[-1] == 1
    dst = here/"results"/f"run-{i}.json"
    assert not dst.exists()
    loop.progress("start", i)
    with open(os.devnull,"w") as silent, contextlib.redirect_stdout(silent):
        loop.configure("development")
        assert not torch.backends.cuda.matmul.allow_tf32
        init = loop.init
        def full(job, logger):
            cfg, module, runner = init(job, logger)
            module.DATA_DIR = str(original/"data")
            return cfg, module, runner
        loop.init = full
        loop.Matrix = chosen.Matrix
        state = loop.Run(job,rule)
        state.plan = plan
        result = state.run()
    tmp = dst.with_suffix(".part")
    tmp.write_text(json.dumps(result, allow_nan=False)+"\n")
    tmp.replace(dst)
    loop.progress("done", i, round(result["elapsed"],2))


if __name__ == "__main__":
    run()
