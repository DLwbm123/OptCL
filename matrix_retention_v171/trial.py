"""Independent development data and observers around the frozen training loop."""
from pathlib import Path
from collections import Counter
import contextlib
import importlib.util
import json
import os
import sys

import torch
import inputs
import diagnostic

root=Path(__file__).resolve().parent
previous=root.parent/"visual_benchmark_v170"
sys.path.insert(0,str(previous))
spec=importlib.util.spec_from_file_location("training",previous/"trial.py")
training=importlib.util.module_from_spec(spec)
spec.loader.exec_module(training)
plan=json.loads((root/"plan.json").read_text())
assert plan["frozen"] and plan["source"]==json.loads((previous/"plan.json").read_text())["source"]
probes=set(plan["probes"])
assert len(probes)==23
init=training.init


class Study(training.Run):
    def setup(self,job,logger):
        cfg,module,runner=init(job,logger)
        assert cfg.n_epochs==20 and cfg.batch_size==128
        module.datasets.CIFAR10=inputs.split(previous/"data"/"cifar-10-batches-py",plan)
        runner.DERPlusPlus=diagnostic.install(runner.DERPlusPlus,self,job[3],probes)
        return cfg,module,runner

    def build(self,model,cfg,saved_codebooks=None,task_id=0):
        opt=super().build(model,cfg,saved_codebooks,task_id)
        return diagnostic.wrap(self,opt,task_id,probes)

    def log(self,record,**kw):
        i=len(self.stages)
        if f"task_summary/task_{i}/time_s" not in record:
            return super().log(record,**kw)
        assert self.phase==i and self.calls==1420 and self.batches==71
        scores=inputs.grid(self.task,self.model,i)
        counts=self.sample_counts.tolist()
        assert sum(counts)==(1420*16 if i else 0)
        assert not any(counts[i+1:]) and len(self.observations)==(len(probes) if i else 0)
        buffer=self.replay.buffer
        assert len(buffer)==200 and buffer._n_seen==180000*(i+1)
        saved=Counter(int(y)//2 for _,y,_ in buffer._data)
        super().log(record,**kw)
        result=self.stages[-1]
        assert all(abs(row["hits"]/row["n"]-a)<1e-6 for row,a in zip(scores,result["all"],strict=True))
        result.update(grid=scores,observations=self.observations,replayed=counts,
                      stored_groups=[saved[j] for j in range(5)])


if __name__=="__main__":
    idx=int(os.environ["ROW"])
    assert int(os.environ["DEVICE"])==plan["device"] and 0<=idx<len(plan["jobs"])
    seed,rule=plan["jobs"][idx]
    job=[1,3,0,seed,int(rule!="reference")]
    path=root/"results"/f"run-{idx}.json"
    assert not path.exists()
    training.progress("start",idx)
    with open(os.devnull,"w") as silent,contextlib.redirect_stdout(silent):
        training.configure("development")
        study=Study(job,rule)
        training.describe=inputs.describe
        training.init=study.setup
        result=study.run()
    tmp=path.with_suffix(".part")
    tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
    tmp.replace(path)
    training.progress("done",idx,round(result["elapsed"],2))
