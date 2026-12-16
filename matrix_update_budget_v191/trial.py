"""Only limit how many entries the pinned training loop takes from its epoch iterator."""
from pathlib import Path
import contextlib
import importlib.util
import json
import os
import sys
import torch

here = Path(__file__).resolve().parent
previous = here.parent/"matrix_signed_response_v185"
sys.path.insert(0, str(previous))
spec = importlib.util.spec_from_file_location("locked", previous/"trial.py")
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
from shared import loop, original


class Capped(loop.Steps):
    def __init__(self, track, epochs):
        cap = track.caps[len(track.stages)]
        assert isinstance(epochs, range) and epochs == range(200)
        assert 0 < cap <= len(epochs)
        super().__init__(track,epochs[:cap])


def run():
    plan = json.loads((here/"plan.json").read_text())
    i = int(os.environ["ROW"])
    job,rule = plan["jobs"][i],plan["rules"][i]
    assert plan["frozen"] and plan["source"] == json.loads((original/"plan.json").read_text())["source"]
    assert job[0]==2 and rule in ("spent","kept") and plan["radius"]==.03 and plan["target"]==.0002
    assert int(os.environ["DEVICE"]) == plan["devices"][i] == 4
    dst = here/"results"/f"run-{i}.json"
    assert not dst.exists()
    loop.progress("start",i)
    with open(os.devnull,"w") as silent,contextlib.redirect_stdout(silent):
        loop.configure("development")
        assert not torch.backends.cuda.matmul.allow_tf32
        loop.Steps,loop.Matrix = Capped,core.Matrix
        core.parent.prev.setup(loop,plan,original)
        state = loop.Run(job,"reset")
        state.plan,state.caps = plan,plan["caps"][i]
        result = state.run()
    assert result["rule"]=="reset"
    result.update(rule=rule,optimizer="reset",caps=state.caps)
    assert all(z["epochs"]<=c for z,c in zip(result["stages"],state.caps,strict=True))
    tmp=dst.with_suffix(".part")
    tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
    tmp.replace(dst)
    loop.progress("done",i,round(result["elapsed"],2))


if __name__=="__main__":
    run()
