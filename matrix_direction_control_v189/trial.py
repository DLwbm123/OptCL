"""Mechanism only. No formal test loader or selection."""
import contextlib
import json
import os
import torch
from control import Matrix, here, core, length, linear
from shared import loop, original


def run():
    plan = json.loads((here/"plan.json").read_text())
    i = int(os.environ["ROW"])
    job = plan["jobs"][i]
    rule = plan["rules"][i]
    assert plan["frozen"] and plan["source"] == json.loads((original/"plan.json").read_text())["source"]
    assert job[0]==2 and rule in ("length","linear") and plan["radius"]==.03
    assert int(os.environ["DEVICE"]) == plan["devices"][i] == 4
    dst = here/"results"/f"run-{i}.json"
    assert not dst.exists()
    loop.progress("start",i)
    with open(os.devnull,"w") as silent,contextlib.redirect_stdout(silent):
        loop.configure("development")
        assert not torch.backends.cuda.matmul.allow_tf32
        core.constrained = length if rule=="length" else linear
        loop.Matrix = Matrix
        core.parent.prev.setup(loop,plan,original)
        state = loop.Run(job,rule)
        state.plan = plan
        result = state.run()
    tmp = dst.with_suffix(".part")
    tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
    tmp.replace(dst)
    loop.progress("done",i,round(result["elapsed"],2))


if __name__=="__main__":
    run()
