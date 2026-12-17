"""Run a compact trace budget in the unmodified task-masked trainer."""
import contextlib
import json
import os
from pathlib import Path
import sys
import torch

here=Path(__file__).resolve().parent
root=here.parent
sys.path[:0]=[str(root/"matrix_dual_transfer_v210"),str(root/"hundred_development_v181")]
from guarded import Grouped
from adapter import Base,loop,original
from development import setup


class TrainerAdapter(Base):
    """Use the trainer's own row masks and best-validation checkpoint."""
    def __init__(self,model,task,state,stage,book):
        super().__init__(model,task,state,stage,book)
        self.op=Grouped(list(self.net.parameters()),stage,state.plan,state.rule,state.batches,
                        getattr(state,"profiles",{}))
        self.selected=None

    @torch.no_grad()
    def validation(self,loss):
        before=self.best_step
        super().validation(loss)
        if self.best_step!=before:
            assert self.best_step==self.op.calls
            self.selected=self.op.snapshot()

    @torch.no_grad()
    def finish(self):
        data=super().finish()
        if not self.private:
            self.selected=self.op.snapshot()
        assert len(self.selected)==data["checks"]["blocks"]
        self.state.profiles=self.selected
        data["optimizer_history"]=sum(t.nbytes for _,t in self.selected.values())
        data["history_step"]=data["selected_step"]
        data["carried"]=sum(len(ps) for ps,k in zip(self.op.groups,self.op.rules,strict=True)
                            if k.prior is not None)
        data["max_excess"]=max(float(k.worst) for k in self.op.rules)
        data["actual_excess"]=max(float(k.safe) for k in self.op.rules)
        data["pre_guard_excess"]=max(float(k.actual) for k in self.op.rules)
        counts=torch.stack([k.counts for k in self.op.rules]).sum(0).tolist()
        data["decisions"]=dict(zip(("observed","blocked","over_one_percent","blocked_work","proposed_work"),counts,strict=True))
        data["rounding_units"]=max(float(k.rounding) for k in self.op.rules)
        data["entry_bytes"]=sum(k.entry_size for k in self.op.rules)
        data["trace_error"]=max(k.trace_error for k in self.op.rules)
        data["proposed_size"]=8*sum(p.numel()//p.shape[0] for p in
                                   self.net.parameters() if p.ndim>1)
        return data


class Study(loop.Run):
    def log(self,record,**kw):
        first=not self.stages
        super().log(record,**kw)
        if first and self.stages:
            z=self.stages[0]
            expected={83101:([.762],1072),83102:([.742],670)}
            assert (z["masked"],z["selected_step"])==expected[self.job[3]]
            loop.progress("matched",1)


def run():
    plan=json.loads((here/"plan.json").read_text())
    i=int(os.environ["ROW"])
    job=plan["jobs"][i]
    assert plan["energy_ratio_limit"]==1. and plan["frozen"] and job[0]==2 and job[-1]==1
    assert plan["source"]==json.loads((original/"plan.json").read_text())["source"]
    assert plan["rate"]==.1 and plan["target"]==.0002 and plan["rules"][i] == "total" and plan["trace"]==.03
    assert int(os.environ["DEVICE"])==plan["devices"][i]==4
    dst=here/"results"/f"run-{i}.json"
    assert not dst.exists()
    loop.progress("start",i)
    with open(os.devnull,"w") as silent,contextlib.redirect_stdout(silent):
        loop.configure("development")
        assert not torch.backends.cuda.matmul.allow_tf32
        loop.Matrix=TrainerAdapter
        setup(loop,plan,original)
        study=Study(job,plan["rules"][i])
        study.plan=plan
        result=study.run()
    temp=dst.with_suffix(".part")
    temp.write_text(json.dumps(result,allow_nan=False)+"\n")
    temp.replace(dst)
    loop.progress("done",i,round(result["elapsed"],2))


if __name__=="__main__":
    run()
