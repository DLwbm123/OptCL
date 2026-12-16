"""Add one inequality on the signed change to the historical response."""
import contextlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import torch

here = Path(__file__).resolve().parent
root = here.parent/"matrix_total_response_v183"
sys.path.insert(0,str(root))
spec = importlib.util.spec_from_file_location("total", root/"trial.py")
parent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)
from risk import constrained, exit_statistics, squared_schedule
from geometry import inner
from lifetime import pool, factor
from exposure import observe
from shared import Matrix as Base, Spectral, loop, original


def stacked(ps, grads=False):
    return torch.stack([(p.grad if grads else p).reshape(p.size(0),-1) for p in ps])


class Operator(Spectral):
    @torch.no_grad()
    def __init__(self, model, stage, plan, states):
        super().__init__(model, stage, plan)
        self.states = []
        for ps in self.groups:
            assert all(p.shape == ps[0].shape for p in ps)
            if ps[0] in states:
                parts = [states[p] for p in ps]
                self.states.append(tuple(torch.stack(x) if x[0] is not None else None
                                         for x in zip(*parts, strict=True)))
            else:
                assert all(p not in states for p in ps)
                self.states.append(None)
        self.measurements = self.total.new_zeros(6)
        self.minimum = self.total.new_zeros(())

    def kernel(self):
        values, changes = [], []
        for ps, state in zip(self.groups,self.states,strict=True):
            w = stacked(ps)
            g = stacked(ps,True)
            radius = self.rate/self.plan["rate"]*self.plan["target"]*math.sqrt(w.size(-2)*w.size(-1))
            if state is None:
                u = parent.prev.transform(g, None, self.metric)
            else:
                w0, b, hb, eb = state
                u, probes = constrained(g,w,w0,b,hb,eb,self.metric)
                pct = torch.cat([inner(u,u).sqrt(), -inner(g,u)],dim=-1).reshape(-1,2)
                changes.append(torch.cat((probes,pct),dim=-1))
            y = w-radius*u
            for p,v in zip(ps,y.unbind(0),strict=True):
                p.copy_(v.view_as(p))
            dx = y-w
            values.append(torch.cat((inner(dx,dx),inner(g,g),-inner(dx,g)),-1).reshape(-1,3))
        for p in self.vectors:
            p.add_(p.grad*self.vector_rate)
        d,g,a = torch.cat(values).double().sum(0).unbind()
        cos = a/(d*g).clamp_min(1e-48).sqrt()
        z = torch.stack([d.sqrt(),cos,cos,(g>0).double(),(a<0).double(),a,a])
        self.total.add_(z)
        self.peak.copy_(torch.maximum(self.peak,z))
        probes = torch.cat(changes)
        self.measurements.add_(probes.double().mean(0))
        self.minimum.copy_(torch.minimum(self.minimum,probes[:,2].amin().double()))


class Matrix(Base):
    @torch.no_grad()
    def __init__(self, model, task, state, stage, book):
        super().__init__(model,task,state,stage,book)
        self.plan = state.plan
        self.carry = state.rule == "signed"
        self.params = parent.prev.shared(model,self.private)
        self.h = getattr(state,"past",None)
        self.e = getattr(state,"linear",None)
        self.constraints = []
        if stage:
            assert self.h is not None and self.carry == (self.e is not None)
            per_param = {}
            self.start = []
            for i,(p,h) in enumerate(zip(self.params,self.h,strict=True)):
                b, log = factor(h,stage,self.plan["radius"])
                w = p.view(p.shape[0],-1).clone()
                self.start.append(w)
                self.constraints.append(log)
                per_param[p] = w,b,h@b,self.e[i]@b if self.carry else None
            self.op = Operator(self.net,stage,self.plan,per_param)
        else:
            assert self.h is self.e is None

    @torch.no_grad()
    def finish(self):
        data = super().finish()
        records, history = [], []
        if self.stage:
            active, before, after, kept, length, minus_work = (
                    self.op.measurements/self.op.calls).tolist()
            err = float(self.op.minimum)
            assert 0 < length <= 1.00001 and minus_work < 0 and err >= -1e-4
            assert 0 <= active <= 1. and 0 <= kept <= 1.00001
            data["checks"].update(weight_ratio=length, active=active, before=before,
                                  after=after, retained=kept, violation=err)
            eta2 = squared_schedule(data["lr"], data["selected_step"], self.plan)
            for i,(p,h,start,log) in enumerate(zip(self.params,self.h,self.start,
                                                 self.constraints,strict=True)):
                w = p.view_as(start)
                a, cross, derivative = exit_statistics(w,start,h,self.e[i] if self.carry else None)
                if self.carry:
                    history.append(derivative)
                price = log["price"]/float(h.trace())
                cap = eta2*p.numel()/price
                log.update(local=a, mixed=cross, risk_change=a+cross, bound=cap)
                assert a+cross <= cap*1.001+1e-7
        if self.stage+1 < self.state.task.n_chunks:
            self.state.past, records = observe(self.model,self.params,
                    self.state.task._train_datasets[self.stage],
                    112487+13*self.state.job[3]+self.stage,self.plan,self.h,pool)
            if self.carry and not self.stage:
                history = [torch.zeros_like(p.reshape(p.size(0),-1)) for p in self.params]
            self.state.linear = history if self.carry else None
            data["optimizer_history"] = sum(b.nbytes for b in self.state.past+history)
        data.update(exposure=records,constraints=self.constraints)
        return data


def run():
    plan = json.loads((here/"plan.json").read_text())
    i = int(os.environ["ROW"])
    job, rule = plan["jobs"][i],plan["rules"][i]
    assert plan["frozen"] and plan["source"] == json.loads((original/"plan.json").read_text())["source"]
    assert job[0] == 2 and rule in ("signed","reset") and plan["radius"] == .03
    assert int(os.environ["DEVICE"]) == plan["devices"][i] == 4
    dst = here/"results"/f"run-{i}.json"
    assert not dst.exists()
    loop.progress("start",i)
    with open(os.devnull,"w") as silent, contextlib.redirect_stdout(silent):
        loop.configure("development")
        assert not torch.backends.cuda.matmul.allow_tf32
        loop.Matrix = Matrix
        parent.prev.setup(loop,plan,original)
        state = loop.Run(job,rule)
        state.plan = plan
        result = state.run()
    tmp = dst.with_suffix(".part")
    tmp.write_text(json.dumps(result, allow_nan=False)+"\n")
    tmp.replace(dst)
    loop.progress("done",i,round(result["elapsed"],2))


if __name__ == "__main__":
    run()
