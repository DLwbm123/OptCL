"""Repeat one development trajectory to locate a one-example aggregate discrepancy."""
import contextlib
import importlib.util
import json
import os
from pathlib import Path
import torch
import sys
from counts import compare
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"matrix_reliability_v201"))
from reliability import Matrix,root,loop,original

here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("source",root/"matrix_source_shift_v197"/"trial.py")
source=importlib.util.module_from_spec(spec)
spec.loader.exec_module(source)
Trace,setup=source.Trace,source.setup


def run():
    previous=source.read_only
    def extended(study,stage):
        z=previous(study,stage)
        if stage==10:
            z["counts"]=compare(study)
        return z
    source.read_only=extended
    plan=json.loads((here/"plan.json").read_text())
    i=int(os.environ["ROW"])
    job,rule=plan["jobs"][i],plan["rules"][i]
    assert plan["source"]==json.loads((original/"plan.json").read_text())["source"]
    assert plan["frozen"] and job[0]==3 and plan["target"]==.0002 and rule=="equal" and job[3]==83101
    assert int(os.environ["DEVICE"])==plan["devices"][i]==4
    dst=here/"results"/f"run-{i}.json"
    assert not dst.exists()
    loop.progress("start",i)
    with open(os.devnull,"w") as silent,contextlib.redirect_stdout(silent):
        loop.configure("development")
        assert not torch.backends.cuda.matmul.allow_tf32
        loop.Matrix=Matrix
        setup(loop,plan,original)
        study=Trace(job,rule)
        study.plan=plan
        init=loop.init
        def prepare(job,logger):
            cfg,module,runner=init(job,logger)
            factory=runner.DERPlusPlus
            def make(*args,**kwargs):
                study.replay=factory(*args,**kwargs)
                return study.replay
            runner.DERPlusPlus=make
            return cfg,module,runner
        loop.init=prepare
        result=study.run()
    temp=dst.with_suffix(".part")
    temp.write_text(json.dumps(result,allow_nan=False)+"\n")
    temp.replace(dst)
    loop.progress("done",i,round(result["elapsed"],2))


if __name__=="__main__":
    run()
