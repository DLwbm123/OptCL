"""One shared step in both development protocols. No formal data initialization."""
import contextlib
from pathlib import Path
import json
import os
import sys
import torch
from relative import Matrix,root
from shared import original,loop
from development import setup

here=Path(__file__).resolve().parent
sys.path.insert(0,str(root/"matrix_channel_path_v186"))
from channel_path import Study


def run():
    plan=json.loads((here/"plan.json").read_text())
    j=int(os.environ["ROW"])
    job=plan["jobs"][j]
    assert plan["frozen"] and plan["source"]==json.loads((original/"plan.json").read_text())["source"]
    assert int(os.environ["DEVICE"])==plan["devices"][j]==4
    assert plan["rules"][j]=="relative" and job[0] in (1,3) and plan["target"]==.0002
    dest=here/"results"/f"run-{j}.json"
    assert not dest.exists()
    loop.progress("start",j)
    with open(os.devnull,"w") as silent,contextlib.redirect_stdout(silent):
        loop.configure("development")
        assert not torch.backends.cuda.matmul.allow_tf32
        if job[0]==1:
            import importlib.util
            p=root/plan["inputs"][0]
            spec=importlib.util.spec_from_file_location("ten",p/"trial.py")
            ten=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(ten)
            recipe=json.loads((p/"plan.json").read_text())
            ten.recorder.inputs.split=lambda path,ignored:ten.dataset.split(path,recipe)
            study=ten.recorder.Study(job,"relative")
            base=ten.recorder.training
            base.init=study.setup
            base.describe=ten.recorder.inputs.describe
            base.Matrix=Matrix
        else:
            recipe=json.loads((root/plan["inputs"][1]/"plan.json").read_text())
            loop.Matrix=Matrix
            setup(loop,recipe,original)
            study=Study(job,"relative")
        assert job in recipe["jobs"] and all(recipe[k]==plan[k] for k in
                      ["target","source","rate","examples","patches"])
        study.plan=plan
        result=study.run()
    temp=dest.with_suffix(".part")
    temp.write_text(json.dumps(result,allow_nan=False)+"\n")
    temp.replace(dest)
    loop.progress("done",j,round(result["elapsed"],2))


if __name__=="__main__":
    run()
