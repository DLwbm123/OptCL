"""Re-enact a fixed training trajectory and instrument a separate evaluation copy."""
import contextlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from readout import Readout

here=Path(__file__).resolve().parent
study=here.parent/"matrix_retention_v171"
config=json.loads((here/"plan.json").read_text())
prior=json.loads((study/"plan.json").read_text())
assert all(config[k]==prior[k] for k in ["source","device","partition","train","heldout","epochs","probes"])
assert config["frozen"] and prior["frozen"]
sys.path.insert(0,str(study))
spec=importlib.util.spec_from_file_location("diagnosis",study/"trial.py")
prev=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prev)
loop=prev.training


class Run(prev.Study):
    def build(self,model,cfg,saved_codebooks=None,task_id=0):
        opt=super().build(model,cfg,saved_codebooks,task_id)
        self.reader=None
        if task_id:
            self.reader=Readout(self.task,model,task_id,config)
            move=opt.step
            def observe(*args,**kw):
                result=move(*args,**kw)
                if self.calls in config["at_steps"]:
                    self.reader.observe(self.calls,model)
                return result
            opt.step=observe
        return opt

    def log(self,record,**kw):
        count=len(self.stages)
        super().log(record,**kw)
        if count and len(self.stages)>count:
            z=self.stages[-1]
            values=self.reader.log
            assert [v["step"] for v in values]==[0]+config["at_steps"]
            assert all((a["hits"],a["within"])==(b["hits"],b["within"])
                       for a,b in zip(z["grid"],values[-1]["views"]["actual"],strict=True))
            z["readouts"]=values
            self.reader=None


if __name__=="__main__":
    row=int(os.environ["ROW"])
    assert int(os.environ["DEVICE"])==config["device"] and 0<=row<len(config["jobs"])
    seed,rule=config["jobs"][row]
    dest=here/"results"/f"run-{row}.json"
    assert not dest.exists()
    loop.progress("start",row)
    with open(os.devnull,"w") as silent,contextlib.redirect_stdout(silent):
        loop.configure("development")
        trial=Run([1,3,0,seed,1],rule)
        loop.describe=prev.inputs.describe
        loop.init=trial.setup
        result=trial.run()
    tmp=dest.with_suffix(".part")
    tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
    tmp.replace(dest)
    loop.progress("done",row,round(result["elapsed"],2))
