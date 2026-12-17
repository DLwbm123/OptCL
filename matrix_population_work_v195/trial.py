"""Identical losses and minibatches to the two shared-output reference streams."""
import contextlib
import json
from pathlib import Path
import os
import sys
import torch
from population import Matrix,loop,original,root

here=Path(__file__).resolve().parent
sys.path.insert(0,str(root/"matrix_channel_path_v186"))
from channel_path import Study
from development import setup


def run():
    plan=json.loads((here/"plan.json").read_text())
    j=int(os.environ["ROW"])
    job,rule=plan["jobs"][j],plan["rules"][j]
    assert plan["frozen"] and plan["source"]==json.loads((original/"plan.json").read_text())["source"]
    assert job[0]==3 and plan["target"]==.0002 and rule in ("half","zero")
    assert int(os.environ["DEVICE"])==plan["devices"][j]==4
    dst=here/"results"/f"run-{j}.json"
    assert not dst.exists()
    loop.progress("start",j)
    with open(os.devnull,"w") as silent,contextlib.redirect_stdout(silent):
        loop.configure("development")
        assert not torch.backends.cuda.matmul.allow_tf32
        setup(loop,plan,original)
        loop.Matrix=Matrix
        state=Study(job,rule)
        state.plan=plan
        result=state.run()
    tmp=dst.with_suffix(".part")
    tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
    tmp.replace(dst)
    loop.progress("done",j,round(result["elapsed"],2))


if __name__=="__main__":
    run()
