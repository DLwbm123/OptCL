"""Replay unchanged training, recording the existing curves and three frozen readouts."""
from pathlib import Path
import json
import os
import sys
import time
import contextlib
import torch
from readout import evaluate

here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root/"cifar_transfer_v180"))
from shared import Matrix,loop,original
sys.path.insert(0,str(root/"hundred_development_v181"))
from development import setup


class Study(loop.Run):
    def __init__(self,job,rule):
        super().__init__(job,rule)
        self.curves=[]

    def log(self,record,**kw):
        i=len(self.stages)
        if "train/acc" in record and "epoch_in_task" in record:
            assert record["task"]==i
            scores=[float(record[f"test/acc_curve/t{k}"]) for k in range(i+1)]
            self.curves.append(dict(epoch=int(record["epoch_in_task"])+1,train=float(record["train/acc"]),
                        loss=float(record["train/loss"]),gradient=float(record["grad/norm_mean"]),all=scores))
        active=f"task_summary/task_{i}/time_s" in record
        super().log(record,**kw)
        if active:
            stage=self.stages[-1]
            stage["curve"]=self.curves
            self.curves=[]
            if i+1 in self.plan["audit"]:
                start=time.monotonic()
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    stage["readout"]=evaluate(self.model,self.task,self.replay,i+1,
                                        self.info["sequence"][i],self.job[3])
                stage["audit_time"]=time.monotonic()-start


def run():
    plan=json.loads((here/"plan.json").read_text())
    j=int(os.environ["ROW"])
    job,rule=plan["jobs"][j],plan["rules"][j]
    assert job[0]==3 and plan["frozen"] and rule=="rms"
    assert int(os.environ["DEVICE"])==plan["devices"][j]==4
    assert plan["source"]==json.loads((original/"plan.json").read_text())["source"]
    dst=here/"results"/f"run-{j}.json"
    assert not dst.exists()
    loop.progress("start",j)
    with open(os.devnull,"w") as silent,contextlib.redirect_stdout(silent):
        loop.configure("development")
        assert not torch.backends.cuda.matmul.allow_tf32
        setup(loop,plan,original)
        loop.Matrix=Matrix
        study=Study(job,rule)
        study.plan=plan
        previous=loop.init
        def prepare(job,logger):
            cfg,module,runner=previous(job,logger)
            constructor=runner.DERPlusPlus
            def capture(*args,**kwargs):
                study.replay=constructor(*args,**kwargs)
                return study.replay
            runner.DERPlusPlus=capture
            return cfg,module,runner
        loop.init=prepare
        record=study.run()
    tmp=dst.with_suffix(".part")
    tmp.write_text(json.dumps(record,allow_nan=False)+"\n")
    tmp.replace(dst)
    loop.progress("done",j,round(record["elapsed"],2))


if __name__=="__main__":
    run()
