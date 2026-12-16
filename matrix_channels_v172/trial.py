"""Same training batches and held-out views as the earlier diagnosis."""
import contextlib
import csv
import importlib.util
import json
import os
from pathlib import Path
import sys
import torch
from update import Operator

here=Path(__file__).resolve().parent
study=here.parent/"matrix_retention_v171"
config=json.loads((here/"plan.json").read_text())
prior=json.loads((study/"plan.json").read_text())


def eligible():
    assert all(config[k]==prior[k] for k in ["source","device","partition","train","heldout","epochs","probes"])
    assert config["frozen"] and prior["frozen"]
    tests=json.loads((here/"checks.json").read_text())
    assert tests["dense_kkt_and_work"]<1e-9 and tests["multiplier_400_cases"]<1e-10
    assert len(set(tests["bytes_after_each_exit"]))==1 and tests["max_merge_residual"]<1e-7
    with (study/"results"/"summary.csv").open() as f:
        rows={r["rule"]:r for r in csv.DictReader(f)}
    assert set(rows)=={"reference","path","base"}
    gap=lambda k:float(rows["reference"][k])-float(rows["path"][k])
    req=config["requirements"]
    return gap("full")>=req["old_gap"] or gap("ap")>=req["ap_gap"]


class Matrix:
    def __init__(self,model,task,state,stage,book):
        self.model=model
        self.state=state
        self.param_groups=[dict(params=list(model.parameters()),lr=config["rate"])]
        assert task.n_chunks==5
        self.op=Operator(model,stage,state.job[3],state.rule,book,config,stage+1<task.n_chunks)
        self.rates=[]

    def zero_grad(self):
        self.model.zero_grad(set_to_none=False)

    def step(self):
        rate=float(self.param_groups[0]["lr"])
        assert rate==config["rate"]*(.5 if self.op.calls<71 else 1.)
        if not self.rates or self.rates[-1][1]!=rate:
            self.rates.append([self.op.calls,rate])
        if rate!=self.op.eta:
            self.op.graph=None
            self.op.vector_rate.mul_(rate/self.op.eta)
            self.op.eta=rate
        self.op.step()

    def finish(self):
        bank,checks=self.op.finish()
        self.state.bank=bank
        assert bank and checks["stored"]==22 and self.op.calls==1420
        return dict(checks=checks,history=bank.nbytes,active_bytes=0 if self.op.rule=="empty" else bank.nbytes,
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
    loop=prev.training
    loop.progress("start",row)
    with open(os.devnull,"w") as silent,contextlib.redirect_stdout(silent):
        loop.configure("development")
        assert not torch.backends.cuda.matmul.allow_tf32
        trial=prev.Study([1,3,0,seed,1],rule)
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
