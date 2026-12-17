"""Use the exact transferred Class-IL trainer, changing the parameter step only."""
import importlib.util
from pathlib import Path
import sys
import contextlib
import os
import json
import torch
from optimizer import root, Rule

here = Path(__file__).resolve().parent
sys.path.insert(0,str(root/"matrix_gradient_profile_v203"))
from adapter import Matrix as Base, Operator, loop, original
previous = root/"class_transfer_pair_v221"
spec = importlib.util.spec_from_file_location("paired_transfer",previous/"trial.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
assert loop is bench.loop


class Grouped(Operator):
    block = Rule


class Matrix(Base):
    operator = Grouped


def run(folder=here, implementation=Matrix):
    plan = json.loads((folder/"plan.json").read_text())
    ref = json.loads((previous/"plan.json").read_text())
    i = int(os.environ["ROW"])
    job = plan["jobs"][i]
    assert plan["frozen"] and plan["development_only"] and job in ref["jobs"] and job[-1]==1
    assert all(plan[k]==ref[k] for k in ("source","transfer","partition","offset","heldout","train",
                                        "rate","epochs","derpp","learning_rate","clip"))
    assert plan["devices"][i]==int(os.environ["DEVICE"])==4
    dst = folder/"results"/f"run-{i}.json"
    assert not dst.exists()
    loop.progress("start",i)
    with open(os.devnull,"w") as silent,contextlib.redirect_stdout(silent):
        loop.configure("development")
        assert not torch.backends.cuda.matmul.allow_tf32
        bench.setup(loop,plan,original)
        loop.Matrix = implementation
        study = loop.Run(job, plan["rules"][i])
        study.plan = plan
        result = study.run()
    tmp = dst.with_suffix(".part")
    tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
    tmp.replace(dst)
    loop.progress("done",i,round(result["elapsed"],2))


if __name__=="__main__":
    run()
