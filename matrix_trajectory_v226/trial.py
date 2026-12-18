"""Run a preregistered training-file split. Treat all matrix parameters alike."""
from pathlib import Path
import os
import sys

import numpy as np
import torch

from optimizer import Block, root

here = Path(__file__).resolve().parent
sys.path.insert(0,str(root/"class_ten_radius_v224"))
from driver import run


def batch(params):
    return torch.stack([p.reshape(p.shape[0],-1) for p in params])


def operator(base):
    from shared import Spectral,loop

    class Group(Spectral):
        @torch.no_grad()
        def __init__(self,model,stage,state):
            super().__init__(model,stage,state.plan)
            self.stage, self.rule, self.cfg = stage,state.rule,state.plan["algorithm"]
            self.rng = torch.Generator().manual_seed(self.cfg["basis_seed"]+stage)
            self.count = state.batches*state.plan["epochs"]
            self.multiplier = self.entry.new_ones(())
            prev = getattr(state,"records",None)
            assert (prev is None)==(stage==0)
            self.blocks = [Block(batch(ps),self.rule,self.cfg,None if prev is None else prev[j],stage)
                           for j,ps in enumerate(self.groups)]
            self.n = sum(map(len,self.groups))
            self.current = self.entry.new_zeros(self.n)
            self.stream = self.source = self.target = None
            self.store = Path("results")/f"length-{state.job[3]}-{stage}.npy"
            if self.rule=="path":
                self.stream = self.entry.new_empty(self.count,self.n)
            elif self.rule=="matched" and stage:
                self.source = torch.from_numpy(np.load(self.store,allow_pickle=False)).to(self.entry)
                assert self.source.shape==(self.count,self.n) and (self.source>=0).all()
                self.target = torch.zeros_like(self.current)

        def kernel(self):
            work, grad, j = [],[],0
            for ps,op in zip(self.groups,self.blocks,strict=True):
                target = None if self.target is None else self.target[j:j+len(ps),None,None]
                z,l,b,c = op.update(batch(ps),batch([p.grad for p in ps]),self.multiplier,target)
                for p,v in zip(ps,z.unbind(),strict=True):
                    p.copy_(v.view_as(p))
                self.current[j:j+len(ps)].copy_(l)
                grad.append(b)
                work.append(c)
                j += len(ps)
            for p in self.vectors:
                p.add_(p.grad*self.vector_rate)
            length = self.current.double().norm()
            gn = torch.cat(grad).double().norm()
            inner = torch.cat(work).double().sum()
            cos = inner/(length*gn).clamp_min(1.e-24)
            line = torch.stack([length,cos,cos,(gn>0).double(),(inner<0).double(),inner,inner])
            self.total.add_(line)
            self.peak.copy_(torch.maximum(self.peak,line))

        @torch.no_grad()
        def step(self,rate):
            if rate!=self.rate:
                self.vector_rate.mul_(rate/self.rate)
                self.rate = rate
                self.multiplier.fill_(rate/self.plan["rate"])
            if self.source is not None:
                self.target.copy_(self.source[self.calls])
            if self.graph is None:
                for ps,op in zip(self.groups,self.blocks,strict=True):
                    if op.sketch is not None and not op.sketch.ready:
                        op.begin(batch([p.grad for p in ps]),self.calls,self.rng)
            ready = all(op.sketch is None or op.sketch.ready for op in self.blocks)
            if self.calls<5 or not ready:
                self.kernel()
            else:
                addresses = [p.grad.data_ptr() for p in self.model.parameters()]
                if self.graph is None:
                    self.addresses = addresses
                    self.graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(self.graph):
                        self.kernel()
                else:
                    assert self.addresses==addresses
                self.graph.replay()
            if self.stream is not None:
                self.stream[self.calls].copy_(self.current)
            self.calls += 1
            if self.calls==32:
                self.early.copy_(self.total/32)

        @torch.no_grad()
        def finish(self):
            check = super().finish()
            assert self.calls==self.count
            if self.stream is not None:
                temp = self.store.with_suffix(".part")
                with temp.open("wb") as f:
                    np.save(f,self.stream.cpu().numpy(),allow_pickle=False)
                temp.replace(self.store)
            self.records = []
            parts = []
            for op in self.blocks:
                group,report = op.finish(self.calls)
                self.records.append(group)
                parts.extend(report)
            check["parts"] = parts
            check["history_bytes"] = sum(rec["L"].nbytes+rec["V"].nbytes+5*8
                                         for group in self.records for col in group for rec in col)
            check["cache_bytes"] = sum(op.bank.inv.nbytes for op in self.blocks if op.bank is not None)
            reject = sum(p["rejected"] for p in parts)/len(parts)
            err = max(p["length_error"] for p in parts)
            loop.progress("audit",self.stage+1,len(parts),round(reject,7),round(err,8),
                          round(sum(p["clipped_ray"] for p in parts)/len(parts),6))
            assert reject<=self.cfg["reject_ceiling"], "excess rejected writes"
            assert err<=self.cfg["match_ceiling"], "failed length match"
            return check

    class Matrix(base):
        def __init__(self,model,task,state,stage,book):
            super().__init__(model,task,state,stage,book)
            assert not self.private
            self.op = Group(model,stage,state)

        @torch.no_grad()
        def finish(self):
            data = super().finish()
            self.state.records = self.op.records
            data.update(optimizer_history=data["checks"]["history_bytes"],
                        continuity_only=False,external_scalar_control=self.op.source is not None)
            return data
    return Matrix


if __name__=="__main__":
    run(here,operator)
