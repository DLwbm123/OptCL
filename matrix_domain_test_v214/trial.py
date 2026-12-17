"""Keep the original four-domain trainer and loss. No validation or replay hooks."""
import contextlib
import json
import os
from pathlib import Path
import sys
import torch

here=Path(__file__).resolve().parent
prior=here.parent/"matrix_dual_transfer_v210"
sys.path.insert(0,str(prior))
from batcher import Grouped
from adapter import Base,loop,original
from shared import audit


class Fixed(Base):
    def __init__(self,model,task,state,stage,book):
        assert state.job[:2]==[0,0] and state.rule=="full"
        assert book is None if stage==0 else torch.equal(book,audit(model))
        self.model,self.net,self.state,self.stage=model,model,state,stage
        self.private=False
        self.param_groups=[dict(params=list(model.parameters()),lr=state.plan["rate"])]
        self.rates=[]
        self.op=Grouped(list(model.parameters()),stage,state.plan,state.rule,state.batches,
                        getattr(state,"profiles",{}))

    @torch.no_grad()
    def finish(self):
        book,s=self.op.close()
        assert s["carried"]==(21 if self.stage else 0) and s["matrices"]==21
        assert s["state"]==291536
        self.state.profiles=book
        self.state.bank=audit(self.model)
        return dict(lr=self.rates,history=s["state"],checks=s)


def validate(plan):
    status=json.loads((prior/"results"/"decision.json").read_text())
    assert all(status["4-"+k][part]["passed"] for k in ("cnn","transformer")
               for part in ("primary","direction"))
    locked=json.loads((prior/"plan.json").read_text())
    assert all(plan[k]==locked[k] for k in ("source","epochs","rate","target","optimizer_inputs","replay_owner"))
    ref=json.loads((original/"plan.json").read_text())
    assert ref["source"]==plan["source"] and plan["frozen"]
    assert plan["jobs"]==[ref["jobs"][k][:-1]+[1] for k in [0,6,8,10,12,14]]
    assert plan["rules"]==["full"]*6 and plan["replay_owner"] is None


def run():
    plan=json.loads((here/"plan.json").read_text())
    validate(plan)
    i=int(os.environ["ROW"])
    job=plan["jobs"][i]
    assert int(os.environ["DEVICE"])==plan["devices"][i]==4
    dst=here/"results"/f"run-{i}.json"
    assert not dst.exists()
    loop.progress("start",i)
    with open(os.devnull,"w") as silent,contextlib.redirect_stdout(silent):
        os.chdir(original)
        loop.configure("development")
        assert not torch.backends.cuda.matmul.allow_tf32
        loop.Matrix=Fixed
        state=loop.Run(job,"full")
        state.plan=plan
        result=state.run()
    temp=dst.with_suffix(".part")
    temp.write_text(json.dumps(result,allow_nan=False)+"\n")
    temp.replace(dst)
    loop.progress("done",i,round(result["elapsed"],2))


if __name__=="__main__":
    run()
