"""Expose the frozen matrix rule to the three original training loops."""
import json
import os
import sys
import random
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from torch import nn

parent=Path(__file__).resolve().parent.parent/"transfer_matrix_v169"
before=Path.cwd()
sys.path.insert(0,str(parent))
try:
    os.chdir(parent)
    from backend import base,cfg,configure,flat
    from stepper import Update
    from streams import leave
finally:
    os.chdir(before)


def blocks(model,private):
    grouped=defaultdict(list)
    vectors=[]
    for p in (model.backbone if private else model).parameters():
        if p.ndim==1:
            vectors.append(p)
        else:
            assert p.ndim in (2,4)
            grouped[tuple(flat(p).shape)].append(p)
    assert all(flat(q).untyped_storage().data_ptr()==q.untyped_storage().data_ptr()
               for ps in grouped.values() for q in ps)
    return list(grouped.values()),vectors


class Current(nn.Module):
    """Task-ID setting only. Parameter rows never move between heads."""
    def __init__(self,model,classes):
        super().__init__()
        self.backbone=model.backbone
        self.rows=torch.tensor(classes,device="cuda",dtype=torch.long)
        self.source=list(model.head.parameters())
        assert [p.shape for p in self.source]==[(100,2048),(100,)]
        self.parts=nn.ParameterList(nn.Parameter(p.detach().index_select(0,self.rows)) for p in self.source)
        assert len(self.rows)==10

    def gather(self):
        for p,q in zip(self.parts,self.source):
            if p.grad is None:
                p.grad=torch.empty_like(p)
            torch.index_select(q.grad,0,self.rows,out=p.grad)

    def write(self):
        for p,q in zip(self.parts,self.source):
            q.index_copy_(0,self.rows,p)

    def read(self):
        for p,q in zip(self.parts,self.source):
            p.copy_(q.index_select(0,self.rows))


class Exit(nn.Module):
    def __init__(self,model,classes,subset):
        super().__init__()
        self.model=model
        self.classes=classes
        self.current=subset

    def forward(self,x):
        out=self.model(x)
        return out if self.classes is None else out.index_select(1,self.classes)

    def batches(self,subset,seed):
        g=torch.Generator().manual_seed(seed)
        iterator=torch.utils.data.DataLoader(subset,batch_size=128,shuffle=True,generator=g)
        for x,y in iterator:
            y=y.cuda()
            if self.classes is not None:
                compare=y.unsqueeze(1)==self.classes
                assert compare.any(1).all()
                y=compare.float().argmax(1)
            yield x.cuda(),y


class Matrix:
    def __init__(self,model,task,state,stage,book):
        self.task=task
        self.model=model
        self.state=state
        self.stage=stage
        self.book=book
        self.private=state.job[0]==2
        self.lr=base.RATE=cfg["rate"]
        self.param_groups=[dict(params=list(model.parameters()),lr=self.lr)]
        groups,vectors=blocks(model,self.private)
        if self.private:
            self.net=Current(model,state.info["sequence"][stage])
            w,b=self.net.parts
            layout=groups,[(w,10)],vectors,[(b,10)]
        else:
            self.net=model
            layout=groups,[],vectors,[]
        assert set(sum(groups,[])+vectors+[p for p,_ in layout[1]+layout[3]])==set(self.net.parameters())
        self.seed=state.job[3]
        cls=Update
        self.check_restore=False
        if state.job[0]==3:
            from audit_state import Boundary,Accurate
            repairs=json.loads(Path(__file__).with_name("recovery.json").read_text())
            cls=Accurate if self.seed in repairs["accumulate64_seeds"] else Boundary
        if self.private:
            repairs=json.loads(Path(__file__).with_name("task_recovery.json").read_text())
            if self.seed in repairs["audit_seeds"]:
                from audit_state import Observed,Accurate
                cls=Accurate if self.seed in repairs["accumulate64_seeds"] else Observed
                self.check_restore=True
        self.update=cls(self.net,layout,book,stage,self.seed+cfg["sketch_stride"]*max(0,stage-1),
                        state.rule,stage+1<task.n_chunks)
        self.best=float("inf")
        self.saved=None
        self.calls=0
        self.best_step=0
        self.multipliers=[]

    def zero_grad(self):
        self.model.zero_grad(set_to_none=False)

    @torch.no_grad()
    def step(self):
        opt=self.update
        rate=float(self.param_groups[0]["lr"])
        if self.lr!=rate:
            opt.lr.mul_(rate/self.lr)
            opt.capture=None
            self.lr=base.RATE=rate
        if not self.multipliers or self.multipliers[-1][1]!=rate:
            self.multipliers.append([self.calls,rate])
        if self.private:
            self.net.gather()
        opt.step()
        if self.private:
            self.net.write()
        self.calls+=1

    def coordinates(self):
        x=self.update
        values=[]
        if x.record:
            values.extend(x.ls+x.rs)
        if self.stage:
            values.extend(x.debt)
            values.extend(part[2] for part in x.history)
            values.extend(part[1] for part in x.coords)
            if x.temporal:
                values.extend(x.prior.sums)
            if self.check_restore:
                values.extend(x.totals.values())
        return values

    @torch.no_grad()
    def validation(self,loss):
        assert self.private and np.isfinite(loss)
        if loss<self.best:
            self.best=loss
            self.best_step=self.calls
            self.saved=[t.clone() for t in self.coordinates()]
            if self.check_restore:
                self.saved_model=[p.detach().clone() for p in self.model.parameters()]

    def finish(self):
        if self.private:
            assert self.saved is not None and 0<self.best_step<=self.calls
            with torch.no_grad():
                self.net.read()
                if self.check_restore:
                    assert all(torch.equal(a,b) for a,b in zip(self.saved_model,self.model.parameters(),strict=True))
                    self.saved_model=None
                for src,dst in zip(self.saved,self.coordinates(),strict=True):
                    dst.copy_(src)
                    if self.check_restore:
                        assert torch.equal(src,dst)
                if self.check_restore:
                    print("restored",self.stage+1,self.best_step,self.calls,file=sys.__stdout__,flush=True)
            self.saved=None
        checks=self.update.verify(self.calls)
        if self.check_restore:
            checks["restored_step"]=self.best_step
        if self.stage+1<self.task.n_chunks:
            module=Exit(self.model,self.net.rows if self.private else None,self.task._train_datasets[self.stage])
            python=random.getstate()
            numpy=np.random.get_state()
            with torch.random.fork_rng(devices=[0]):
                torch.manual_seed(87141+self.seed*100+self.stage)
                self.state.bank=leave(module,module,self.stage,self.seed,self.update,True)
            random.setstate(python)
            np.random.set_state(numpy)
            assert self.state.bank.tasks==self.stage+1
        return dict(checks=checks,lr=self.multipliers,selected_step=self.best_step or self.calls,
                    history=self.state.bank.nbytes if self.state.bank else 0)
