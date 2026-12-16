"""Run the unchanged shared-matrix proposal on the ten-class development split."""
import contextlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import torch

here=Path(__file__).resolve().parent
ten=here.parent/"matrix_scale_v176"
data=here.parent/"matrix_retention_v171"
prior=here.parent/"matrix_switch_probe_v190"


def load(directory, name):
    sys.path.insert(0,str(directory))
    spec=importlib.util.spec_from_file_location(name,directory/"trial.py")
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


chosen=load(prior,"chosen")
recorder=load(data,"recorder")
sys.path.insert(0,str(ten))
import dataset


def run():
    plan=json.loads((here/"plan.json").read_text())
    original=json.loads((ten/"plan.json").read_text())
    policy=json.loads((prior/"plan.json").read_text())
    assert all(plan[k]==original[k] for k in ["partition","heldout","offset","train","probes","epochs"])
    assert all(plan[k]==policy[k] for k in ["source","target","rate","radius","examples","patches"])
    i=int(os.environ["ROW"])
    job=plan["jobs"][i]
    assert plan["frozen"] and job[0]==1 and int(os.environ["DEVICE"])==plan["devices"][i]==4
    assert plan["rules"][i]=="reset"
    dst=here/"results"/f"run-{i}.json"
    assert not dst.exists()
    recorder.inputs.split=lambda path,ignored:dataset.split(path,plan)
    loop=recorder.training
    loop.progress("start",i)
    with open(os.devnull,"w") as silent,contextlib.redirect_stdout(silent):
        loop.configure("development")
        assert not torch.backends.cuda.matmul.allow_tf32
        state=recorder.Study(job,"reset")
        state.plan=plan
        loop.Matrix=chosen.Matrix
        loop.init=state.setup
        loop.describe=recorder.inputs.describe
        result=state.run()
    tmp=dst.with_suffix(".part")
    tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
    tmp.replace(dst)
    loop.progress("done",i,round(result["elapsed"],2))


if __name__=="__main__":
    run()
