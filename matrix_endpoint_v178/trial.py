"""Run the exact fixed-size direction, with additional terminal measurements."""
import contextlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from terminal import Terminal

here=Path(__file__).resolve().parent
config=json.loads((here/"plan.json").read_text())
older=here.parent/"matrix_velocity_v175"
study=here.parent/"matrix_retention_v171"
sys.path.insert(0,str(older))
sys.path.insert(0,str(study))


def load(name,base):
    spec=importlib.util.spec_from_file_location(name,base/"trial.py")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


variant=load("variant",older)
prev=load("diagnosis",study)
loop=prev.training
assert all(config[k]==variant.config[k] for k in ["source","rate","target","partition","train",
                                                  "heldout","epochs","probes","device"])


class Run(prev.Study):
    def build(self,model,cfg,saved_codebooks=None,task_id=0):
        opt=super().build(model,cfg,saved_codebooks,task_id)
        self.reader=None
        move=opt.step
        def update(*args,**kw):
            val=move(*args,**kw)
            if self.calls>1420-config["window"]:
                if self.reader is None:
                    self.reader=Terminal(model,self.task,task_id)
                self.reader.capture(model)
            return val
        opt.step=update
        return opt

    def log(self,record,**kw):
        n=len(self.stages)
        super().log(record,**kw)
        if len(self.stages)>n:
            z=self.stages[-1]
            results=self.reader.finish(self.model)
            assert all(a["correct"][-1]==b["hits"] for a,b in zip(results,z["grid"],strict=True))
            z["terminal"]=results
            self.reader=None


if __name__=="__main__":
    row=int(os.environ["ROW"])
    assert config["frozen"] and config["device"]==int(os.environ["DEVICE"])
    seed,rule=config["jobs"][row]
    assert rule=="rms"
    path=here/"results"/f"run-{row}.json"
    assert not path.exists()
    loop.progress("start",row)
    with open(os.devnull,"w") as silent,contextlib.redirect_stdout(silent):
        loop.configure("development")
        trial=Run([1,3,0,seed,1],rule)
        loop.describe=prev.inputs.describe
        loop.init=trial.setup
        loop.Matrix=variant.Matrix
        result=trial.run()
    tmp=path.with_suffix(".part")
    tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
    tmp.replace(path)
    loop.progress("done",row,round(result["elapsed"],2))
