"""Locked transfer of the independent matrix update to a task-ID protocol."""
import contextlib
import json
import os
from pathlib import Path
import sys
import torch

here=Path(__file__).resolve().parent
root=here.parent
sys.path[:0]=[str(root/"matrix_gradient_profile_v203"),str(root/"hundred_development_v181")]
from adapter import Base,Operator,loop,original
from development import setup


class TrainerAdapter(Base):
    """Training-loop responsibilities include row masks and restoring a checkpoint."""
    def __init__(self,model,task,state,stage,book):
        super().__init__(model,task,state,stage,book)
        assert self.private and state.rule=="drift"
        self.op=Operator(self.net,stage,state.plan,state.rule,state.batches,
                         getattr(state,"profiles",None))
        self.snapshot=None

    @torch.no_grad()
    def validation(self,loss):
        # Snapshot model and history at the same internally chosen epoch.
        # The optimizer consumes neither a validation batch nor its loss.
        before=self.best_step
        super().validation(loss)
        if self.best_step!=before:
            assert self.best_step==self.op.calls
            self.snapshot=[q.export(self.op.calls) for q in self.op.rules]

    @torch.no_grad()
    def finish(self):
        data=super().finish()
        assert self.snapshot and sum(map(len,self.snapshot))==6
        self.state.profiles=self.snapshot
        data["optimizer_history"]=sum(q.nbytes for q in self.snapshot)
        data["profiles"]=[dict(columns=q.shape[-1],matrices=len(q),
                               norm=float(q.norm(dim=-1).mean())) for q in self.snapshot]
        data["history_step"]=self.best_step
        return data


class Study(loop.Run):
    def log(self,record,**kw):
        first=not self.stages
        super().log(record,**kw)
        if first and self.stages:
            expected={83101:([.762],1072),83102:([.742],670)}
            z=self.stages[0]
            assert (z["masked"],z["selected_step"])==expected[self.job[3]]
            loop.progress("matched",1)


def run():
    plan=json.loads((here/"plan.json").read_text())
    i=int(os.environ["ROW"])
    job=plan["jobs"][i]
    assert plan["frozen"] and job[0:3]==[2,0,0] and plan["rules"][i]=="drift"
    assert plan["source"]==json.loads((original/"plan.json").read_text())["source"]
    assert plan["rate"]==.1 and plan["target"]==.0002
    assert int(os.environ["DEVICE"])==plan["devices"][i]==4
    dst=here/"results"/f"run-{i}.json"
    assert not dst.exists()
    loop.progress("start",i)
    with open(os.devnull,"w") as silent,contextlib.redirect_stdout(silent):
        loop.configure("development")
        assert not torch.backends.cuda.matmul.allow_tf32
        loop.Matrix=TrainerAdapter
        setup(loop,plan,original)
        study=Study(job,"drift")
        study.plan=plan
        result=study.run()
    temp=dst.with_suffix(".part")
    temp.write_text(json.dumps(result,allow_nan=False)+"\n")
    temp.replace(dst)
    loop.progress("done",i,round(result["elapsed"],2))


if __name__=="__main__":
    run()
