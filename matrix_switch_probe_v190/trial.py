"""One task-local geometry transfer and a two-stage diagnostic of the original step."""
import contextlib
from pathlib import Path
import os
import json
import sys
import time
import torch
from readout import assess,snapshot

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"matrix_channel_path_v186"))
import channel_path as cp
from shared import Matrix as Base,loop,original
from development import setup


class Matrix(Base):
    @torch.no_grad()
    def __init__(self,model,task,state,stage,book):
        super().__init__(model,task,state,stage,book)
        self.plan = state.plan
        self.params = cp.adapter.shared(model,False)
        self.constraints = []
        self.h = getattr(state,"past",None)
        if state.rule=="reset" and stage:
            states, self.initial = {}, []
            for p,h in zip(self.params,self.h,strict=True):
                w = p.view(p.shape[0],-1).clone()
                b,stats = cp.factor(h,stage,self.plan["radius"])
                self.constraints.append(stats)
                self.initial.append(w)
                states[p] = w,b,h@b,torch.zeros_like(w)
            self.op = cp.Operator(model,stage,state.plan,states,True)

    @torch.no_grad()
    def finish(self):
        data = super().finish()
        if self.state.rule=="prefix":
            return data
        items = []
        if self.stage:
            norm,rate,kept = (self.op.audit/self.op.calls).tolist()
            assert 0<norm<=1.00001 and 0<=kept<1.00002 and float(self.op.low)>=-1e-4
            data["checks"].update(weight_ratio=norm,active=rate,retained=kept,violation=float(self.op.low))
            eta = cp.squared_schedule(data["lr"],data["selected_step"],self.plan)
            for p,h,w,stats in zip(self.params,self.h,self.initial,self.constraints,strict=True):
                local,_,_ = cp.response_change(p.view_as(w),w,h,None)
                bound = eta*p.numel()*float(h.trace())/stats["price"]
                stats.update(element_count=p.numel(),local=local,bound=bound)
                assert local<=bound*1.001+1.e-7
        if self.stage+1<self.state.task.n_chunks:
            self.state.past,items = cp.observe(self.model,self.params,
                    self.state.task._train_datasets[self.stage],
                    112487+13*self.state.job[3]+self.stage,self.plan,self.h,cp.pool)
            data["optimizer_history"] = sum(p.nbytes for p in self.state.past)
        data.update(exposure=items,constraints=self.constraints)
        return data


class Done(Exception):
    """Stop the explicitly limited two-task prefix."""


class Study(cp.Study):
    def build(self,model,cfg,saved_codebooks=None,task_id=0):
        opt = super().build(model,cfg,saved_codebooks,task_id)
        self.initial_state = snapshot(model) if task_id+1 in self.plan["audit"] else None
        return opt

    def log(self,record,**kw):
        stage = len(self.stages)+1
        active = f"task_summary/task_{stage-1}/time_s" in record
        super().log(record,**kw)
        if active and self.initial_state is not None:
            t = time.monotonic()
            values = assess(self.model,self.task,stage,self.initial_state,self.info["sequence"][stage-1])
            self.initial_state = None
            a = self.stages[-1]["all"]
            assert abs(values[0]["old"]-a[-2])<1e-6 and abs(values[0]["new"]-a[-1])<1e-6
            assert abs(values[-1]["old"]-self.stages[-2]["all"][-1])<1e-6
            self.stages[-1].update(probes=values,audit_seconds=time.monotonic()-t)
            if stage==2 and self.rule=="prefix":
                raise Done()


def execute():
    plan = json.loads((here/"plan.json").read_text())
    j = int(os.environ["ROW"])
    job,rule = plan["jobs"][j],plan["rules"][j]
    assert plan["frozen"] and plan["source"]==json.loads((original/"plan.json").read_text())["source"]
    assert job[0]==3 and rule in ("prefix","reset") and plan["radius"]==.03
    assert int(os.environ["DEVICE"])==plan["devices"][j]==4
    dst = here/"results"/f"run-{j}.json"
    assert not dst.exists()
    loop.progress("start",j)
    with open(os.devnull,"w") as silent, contextlib.redirect_stdout(silent):
        loop.configure("development")
        assert not torch.backends.cuda.matmul.allow_tf32
        loop.Matrix=Matrix
        setup(loop,plan,original)
        study=Study(job,rule)
        study.plan=plan
        start=time.monotonic()
        try:
            result=study.run()
            assert rule=="reset"
        except Done:
            assert rule=="prefix" and len(study.stages)==2
            result=dict(job=job,rule=rule,info=study.info,stages=study.stages,gpu=4,
                        elapsed=time.monotonic()-start,diagnostic_only=True)
    tmp=dst.with_suffix(".part")
    tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
    tmp.replace(dst)
    loop.progress("done",j,round(result["elapsed"],2))


if __name__=="__main__":
    execute()
