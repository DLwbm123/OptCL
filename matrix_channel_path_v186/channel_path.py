"""Accumulate historical response on channel vectors in a shared output stream."""
from pathlib import Path
import math
import sys
import torch

root = Path(__file__).resolve().parent.parent
for item in ("matrix_channel_response_v184","matrix_total_response_v183","matrix_signed_response_v185"):
    sys.path.insert(0, str(root/item))
from channels import adapter, observe, proposal, right
from lifetime import pool, factor
from geometry import inner, tr
from shared import Spectral, Matrix as Base, loop
from risk import squared_schedule


def path_step(g, w, w0, b, hb, eb, metric):
    h = right(g,b)
    q = right(w-w0,hb)+eb
    q = q/inner(q,q).sqrt().clamp_min(1.e-20)
    transpose = h.size(-2)>h.size(-1)
    if transpose:
        h,q = tr(h),tr(q)
    a = metric(h)
    y, v = a@h, a@q
    price = (-inner(y,q)).clamp_min(0)/inner(q,v).clamp_min(1.e-20)
    z = y+price*v
    u = z/torch.maximum(inner(z,z),inner(y,y)).sqrt().clamp_min(1.e-20)
    residual = inner(q,u)
    kept = inner(h,u)*inner(y,y).sqrt()/inner(h,y).clamp_min(1.e-20)
    return right(tr(u) if transpose else u, tr(b)), (price>0).float(), kept, residual


def response_change(w, w0, h, e):
    d = w.double()-w0.double()
    new = right(d[None],h.double()[None])[0]
    local = float((d*new).sum())
    if e is None:
        return local,0.,None
    cross = 2*float((d*e.double()).sum())
    return local,cross,(new+e.double()).float()


def stack(ps,grad=False):
    return torch.stack([(p.grad if grad else p).reshape(p.shape[0],-1) for p in ps])


class Operator(Spectral):
    @torch.no_grad()
    def __init__(self,model,stage,plan,states,carry):
        super().__init__(model,stage,plan)
        self.carry = carry
        self.arguments = []
        for ps in self.groups:
            assert all(p.shape == ps[0].shape for p in ps)
            group = [states[p] for p in ps]
            self.arguments.append(tuple(torch.stack(v) for v in zip(*group,strict=True)))
        self.audit = self.total.new_zeros(3)
        self.low = self.total.new_zeros(())

    def kernel(self):
        counted, probes = [], []
        for ps,args in zip(self.groups,self.arguments,strict=True):
            w,g = stack(ps),stack(ps,True)
            if self.carry:
                u,active,kept,error = path_step(g,w,*args,self.metric)
                self.low.copy_(torch.minimum(self.low,error.amin().double()))
            else:
                u = proposal(g,args[0],self.metric,False)
                active,kept = torch.zeros_like(inner(g,g)),torch.ones_like(inner(g,g))
            probes.append(torch.cat((inner(u,u).sqrt(),active,kept),-1).reshape(-1,3))
            value = self.rate/self.plan["rate"]*self.plan["target"]*math.sqrt(w.size(-1)*w.size(-2))
            y = w-value*u
            for p,t in zip(ps,y.unbind(0),strict=True):
                p.copy_(t.view_as(p))
            dx = y-w
            counted.append(torch.cat((inner(dx,dx),inner(g,g),-inner(dx,g)),dim=-1).reshape(-1,3))
        for p in self.vectors:
            p.add_(p.grad*self.vector_rate)
        self.audit.add_(torch.cat(probes).double().mean(0))
        d,g,work = torch.cat(counted).double().sum(0).unbind()
        cos = work/(d*g).clamp_min(1.e-48).sqrt()
        a = torch.stack((d.sqrt(),cos,cos,(g>0).double(),(work<0).double(),work,work))
        self.total.add_(a)
        self.peak.copy_(torch.maximum(self.peak,a))


class Matrix(Base):
    @torch.no_grad()
    def __init__(self,model,task,state,stage,book):
        super().__init__(model,task,state,stage,book)
        assert not self.private and state.rule in ("signed","total")
        self.carry = state.rule == "signed"
        self.plan = state.plan
        self.params = adapter.shared(model,False)
        self.h, self.e = getattr(state,"past",None),getattr(state,"linear",None)
        self.constraints = []
        if not stage:
            assert self.h is self.e is None
            return
        assert self.carry == (self.e is not None)
        states, self.initial = {}, []
        for i,(p,h) in enumerate(zip(self.params,self.h,strict=True)):
            b,log = factor(h,stage,self.plan["radius"])
            w = p.view(p.size(0),-1).clone()
            self.initial.append(w)
            states[p] = (w,b,h@b,right(self.e[i][None],b[None])[0]) if self.carry else (b,)
            self.constraints.append(log)
        self.op = Operator(self.net,stage,self.plan,states,self.carry)

    @torch.no_grad()
    def finish(self):
        data = super().finish()
        updates, records = [], []
        if self.stage:
            length,active,kept = (self.op.audit/self.op.calls).tolist()
            violation = float(self.op.low)
            assert 0. < length < 1.00001 and 0. <= active <= 1. and 0. <= kept < 1.00002
            assert violation >= -1e-4
            data["checks"].update(weight_ratio=length,active=active,retained=kept,violation=violation)
            scale = squared_schedule(data["lr"],data["selected_step"],self.plan)
            for i,(p,h,w0,z) in enumerate(zip(self.params,self.h,self.initial,self.constraints,strict=True)):
                local,cross,drift = response_change(p.view_as(w0),w0,h,self.e[i] if self.carry else None)
                bound = scale*p.numel()*float(h.trace())/z["price"]
                z.update(local=local,element_count=p.numel(),bound=bound)
                if self.carry:
                    z.update(mixed=cross,change=local+cross)
                    assert local+cross <= bound*1.001+1e-7
                    updates.append(drift)
        if self.stage+1 < self.state.task.n_chunks:
            self.state.past,records = observe(self.model,self.params,
                    self.state.task._train_datasets[self.stage],
                    112487+13*self.state.job[3]+self.stage,self.plan,self.h,pool)
            if self.carry and not self.stage:
                updates = [torch.zeros_like(p.reshape(p.size(0),-1)) for p in self.params]
            self.state.linear = updates if self.carry else None
            data["optimizer_history"] = sum(z.nbytes for z in self.state.past+updates)
        data.update(exposure=records,constraints=self.constraints)
        return data


class Study(loop.Run):
    """The pinned runner already evaluates the task mask. Keep those aggregates."""
    def log(self,record,**kw):
        j = len(self.stages)
        prefix = f"task_summary/task_{j}/"
        if prefix+"time_s" in record:
            within = [float(record[prefix+"til_acc_on_t"+str(i)]) for i in range(j+1)]
            super().log(record,**kw)
            assert len(self.stages)==j+1
            self.stages[-1]["within"] = within
        else:
            super().log(record,**kw)
