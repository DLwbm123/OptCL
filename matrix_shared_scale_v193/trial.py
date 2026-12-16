"""Paired vector sensitivity at fixed matrix geometry. Same frozen upstream objective."""
import contextlib
import json
from pathlib import Path
import importlib.util
import os
import sys
import torch
from link import attach

here=Path(__file__).resolve().parent
prev=here.parent/"matrix_switch_probe_v190"
sys.path.insert(0,str(prev))
spec=importlib.util.spec_from_file_location("inspect_switch",prev/"trial.py")
core=importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
from shared import loop,original


class Coupled:
    def __init__(self,model,task,state,stage,book):
        super().__init__(model,task,state,stage,book)
        self.report = attach(self.op) if stage else None

    @torch.no_grad()
    def finish(self):
        data=super().finish()
        if self.report is not None:
            data["scale"]=self.report()
        return data


class Linked(Coupled,core.Matrix):
    pass


class Soft(Coupled,core.cp.Matrix):
    pass


def execute():
    plan=json.loads((here/"plan.json").read_text())
    j=int(os.environ["ROW"])
    job,rule,history=plan["jobs"][j],plan["rules"][j],plan["previous"][j]
    assert plan["frozen"] and plan["source"]==json.loads((original/"plan.json").read_text())["source"]
    assert job[0]==3 and plan["radius"]==.03 and plan["target"]==.0002
    assert (rule,history) in (("linked","reset"),("soft","total"))
    assert int(os.environ["DEVICE"])==plan["devices"][j]==4
    dst=here/"results"/f"run-{j}.json"
    assert not dst.exists()
    loop.progress("start",j)
    with open(os.devnull,"w") as silent,contextlib.redirect_stdout(silent):
        loop.configure("development")
        assert not torch.backends.cuda.matmul.allow_tf32
        loop.Matrix=Linked if rule=="linked" else Soft
        core.setup(loop,plan,original)
        study=core.Study(job,history)
        study.plan=plan
        raw=study.run()
    assert raw["rule"]==history
    raw.update(rule=rule,matrix=history)
    tmp=dst.with_suffix(".part")
    tmp.write_text(json.dumps(raw,allow_nan=False)+"\n")
    tmp.replace(dst)
    loop.progress("done",j,round(raw["elapsed"],2))


if __name__=="__main__":
    execute()
