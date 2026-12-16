"""Repeat the frozen estimator with new seeds and disjoint holdout IDs."""
import contextlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import torch
import dataset
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"matrix_velocity_v175"))
from velocity import Velocity


class Unit:
    """Same per-entry step size, with the identity in place of the polynomial."""
    def __call__(self,g):
        return self

    def __matmul__(self,x):
        return x


here=Path(__file__).resolve().parent
study=here.parent/"matrix_retention_v171"
config=json.loads((here/"plan.json").read_text())
prior=json.loads((study/"plan.json").read_text())


def eligible():
    assert all(config[k]==prior[k] for k in ["source","partition","train","heldout","epochs","probes"])
    assert config["frozen"] and prior["frozen"]
    return config["target"]==.0002 and config["offset"]==500


class Matrix:
    def __init__(self,model,task,state,stage,book):
        self.model=model
        self.state=state
        self.param_groups=[dict(params=list(model.parameters()),lr=config["rate"])]
        assert task.n_chunks==5
        self.op=Velocity(model,stage,book,"rms",dict(config,beta=31/32))
        assert not self.op.acc and state.rule in ("rms","linear")
        if state.rule=="linear":
            self.op.metric=Unit()
        self.rates=[]

    def zero_grad(self):
        self.model.zero_grad(set_to_none=False)

    def step(self):
        rate=float(self.param_groups[0]["lr"])
        assert rate==config["rate"]*(.5 if self.op.calls<71 else 1.)
        if not self.rates or self.rates[-1][1]!=rate:
            self.rates.append([self.op.calls,rate])
        self.op.step(rate)

    def finish(self):
        bank,checks=self.op.finish()
        if bank is not None:
            self.state.bank=bank
        bank=self.state.bank
        assert bank is not None and self.op.calls==1420
        return dict(checks=checks,history=bank.nbytes,
                    selected_step=self.op.calls,lr=self.rates)


def run():
    assert eligible()
    row=int(os.environ["ROW"])
    assert int(os.environ["DEVICE"])==config["device"] and 0<=row<len(config["jobs"])
    seed,rule=config["jobs"][row]
    dest=here/"results"/f"run-{row}.json"
    assert not dest.exists()
    sys.path.insert(0,str(study))
    spec=importlib.util.spec_from_file_location("diagnosis",study/"trial.py")
    prev=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prev)
    prev.inputs.split=lambda root,plan:dataset.split(root,config)
    loop=prev.training
    loop.progress("start",row)
    with open(os.devnull,"w") as silent,contextlib.redirect_stdout(silent):
        loop.configure("development")
        assert not torch.backends.cuda.matmul.allow_tf32
        trial=prev.Study([1,3,0,seed,int(rule!="reference")],rule)
        loop.describe=prev.inputs.describe
        loop.init=trial.setup
        loop.Matrix=Matrix
        result=trial.run()
    tmp=dest.with_suffix(".part")
    tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
    tmp.replace(dest)
    loop.progress("done",row,round(result["elapsed"],2))


if __name__=="__main__":
    run()
