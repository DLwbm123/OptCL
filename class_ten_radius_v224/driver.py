"""Share one matrix step and one validation split per benchmark."""
import contextlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import torch

root = Path(__file__).resolve().parent.parent
refs = {220:"class_replay_pair_v220",221:"class_transfer_pair_v221"}


def build(number):
    prior = root/refs[number]
    spec = importlib.util.spec_from_file_location("outer_study",prior/"trial.py")
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)
    from shared import Matrix,loop,original
    assert loop is benchmark.loop
    return benchmark,Matrix,loop,original


def operator(base):
    class Amplitude(base):
        def __init__(self,model,task,state,stage,book):
            super().__init__(model,task,state,stage,book)
            self.rms = state.plan["amplitudes"][state.rule]
            self.op.plan = dict(state.plan,target=self.rms)
            self.nominal_norm = self.rms*sum(p.numel() for group in self.op.groups for p in group)**.5

        def finish(self):
            row = super().finish()
            row.update(rms=self.rms,nominal_norm=self.nominal_norm)
            assert row["checks"]["steps"] == self.op.calls and not self.private
            return row
    return Amplitude


def run(folder,make=operator):
    plan = json.loads((folder/"plan.json").read_text())
    prior = root/refs[plan["reference"]]
    ref = json.loads((prior/"plan.json").read_text())
    i = int(os.environ["ROW"])
    job = plan["jobs"][i]
    assert plan["frozen"] and plan["development_only"] and job in ref["jobs"] and job[-1]==1
    assert all(plan[k]==ref[k] for k in ("source","partition","offset","heldout","train","rate",
                                         "epochs","derpp","target","transfer","learning_rate","clip") if k in ref)
    assert plan["devices"][i]==int(os.environ["DEVICE"])==4
    bench,base,loop,original = build(plan["reference"])
    dst = folder/"results"/f"run-{i}.json"
    assert not dst.exists()
    loop.progress("start",i)
    with open(os.devnull,"w") as silent,contextlib.redirect_stdout(silent):
        loop.configure("development")
        assert not torch.backends.cuda.matmul.allow_tf32
        bench.setup(loop,plan,original)
        loop.Matrix = make(base)
        study = loop.Run(job, plan["rules"][i])
        study.plan = plan
        result = study.run()
    tmp = dst.with_suffix(".part")
    tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
    tmp.replace(dst)
    loop.progress("done",i,round(result["elapsed"],2))


def numeric(folder):
    plan = json.loads((folder/"plan.json").read_text())
    _,base,_,_ = build(plan["reference"])
    from shared import Spectral
    torch.manual_seed(8811)
    model = torch.nn.Sequential(torch.nn.Linear(8,7),torch.nn.Linear(7,3)).double()
    params = list(model.parameters())
    for p in params:
        p.grad = torch.randn_like(p)
    initial = [p.detach().clone() for p in params]
    vectors,matrices = [],[]
    for name in ("half","double"):
        with torch.no_grad():
            for p,before in zip(params,initial,strict=True):
                p.copy_(before)
            op = Spectral(model,0,dict(plan,target=plan["amplitudes"][name]))
            op.step(plan["rate"])
            matrix = torch.cat([(p-q).flatten() for p,q in zip(params,initial,strict=True) if p.ndim==2])
            vector = torch.cat([(p-q).flatten() for p,q in zip(params,initial,strict=True) if p.ndim==1])
            assert abs(float(matrix.square().mean().sqrt())-plan["amplitudes"][name])<1.e-12
            matrices.append(matrix)
            vectors.append(vector)
    assert torch.equal(*vectors)
    err = float((matrices[1]-4*matrices[0]).abs().max())
    assert err<1.e-12
    data = dict(reference=plan["reference"],fixed_vector_step=True,ratio_error=err,
                measured_rms=[float(q.square().mean().sqrt()) for q in matrices])
    (folder/"checks.json").write_text(json.dumps(data,indent=2)+"\n")
    print(data)
