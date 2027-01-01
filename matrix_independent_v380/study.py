"""Use one copy of the pinned domain trainer, with a new data source and 65 outputs."""
import contextlib
import json
import os
from pathlib import Path
import sys
from collections import Counter

import numpy as np
import torch

from check import archive, here, load, out, validate, verify, hits, check_repeat
from readout import audit

sys.path.insert(0,str(here.parent))
from matrix_balanced_v375.response_adam import ResponseAdam
from matrix_probe_v364.optimizer import gram_error


def adam_steps(op,ps):
    if not op.state:
        return 0
    steps={int(op.state[p]["step"]) for p in ps}
    assert len(steps)==1
    return next(iter(steps))


class Instrument:
    """Optimizer lifetime only. No access to labels, activations or future data."""

    def __init__(self,model,task,run,stage,book):
        assert run.rule in ("response","restart","continuous") and book is None
        self.run=run
        self.ps=list(model.parameters())
        if stage==0 or run.rule=="restart":
            if run.rule=="response":
                run.core=ResponseAdam(self.ps,lr=run.cfg.lr)
            else:
                run.core=run.process(model,run.cfg,saved_codebooks=None,task_id=stage)
                assert type(run.core) is torch.optim.Adam
            assert not run.core.state
        self.core=run.core
        self.param_groups=self.core.param_groups
        assert len(self.param_groups)==1
        g=self.param_groups[0]
        assert g["lr"]==5.e-5 and g["betas"]==(.9,.999) and g["weight_decay"]==0 and g["eps"]==1.e-8
        if run.rule=="response":
            assert g["gain"]==run.settings["gain"] and g["seed"]==0
        self.start=adam_steps(self.core,self.ps)
        assert self.start==(0 if run.rule=="restart" else sum(t["steps"]for t in run.stages))

    def zero_grad(self):
        self.core.zero_grad()

    def step(self):
        return self.core.step()

    @torch.no_grad()
    def finish(self):
        end=adam_steps(self.core,self.ps)
        assert end==self.start+self.run.calls
        tick=self.param_groups[0].get("tick")
        gram=0.
        if self.run.rule=="response":
            assert tick==end
            gram=gram_error(self.core)
            assert 0<=gram<.001
        return dict(start_step=self.start,end_step=end,tick=tick,
                    history=self.run.byte_count(self.core.state),gram=gram)


def describe(ds,job,plan,book):
    """Cross-check upstream class-stratified split, including the exact test indices."""
    _,_,order,seed,_=job
    names=ds._task_schedule
    assert ds.n_chunks==4 and names==plan["orders"][order]
    tr=ds._train_datasets[0].dataset
    te=ds._task_test_datasets[0].dataset
    assert len(tr.datasets)==len(te.datasets)==4
    rng=np.random.RandomState(seed)
    by_domain={}
    for name,a,b in zip(plan["domains"],tr.datasets,te.datasets):
        assert a.dataset.classes==b.dataset.classes==book["labels"]
        assert a.dataset.targets==b.dataset.targets==[v[1] for v in book["index"][name]]
        targets=np.asarray(a.dataset.targets)
        cnt=Counter(a.dataset.targets)
        assert sorted(cnt)==list(range(65))
        A,B=[],[]
        for c in range(65):
            ids=np.flatnonzero(targets==c)
            rng.shuffle(ids)
            nt=max(1,int(round(len(ids)*.2)))
            A.extend(ids[nt:].tolist())
            B.extend(ids[:nt].tolist())
        assert A==list(a.indices) and B==list(b.indices) and not set(A).intersection(B)
        assert len(A)+len(B)==len(targets)
        by_domain[name]=[cnt[k] for k in range(65)]
    return dict(train=[len(x) for x in ds._train_datasets],
                tests=[len(x) for x in ds._task_test_datasets],
                sequence=names,by_class=[by_domain[d] for d in names])


def adapt(cfg,task,runner,plan,book):
    """Keep all upstream image transforms, the model architecture and the loss."""
    ds=runner.TASKS["PACS"]
    assert ds is task.PACS
    ds.CLASSES=book["labels"]
    ds.DOMAINS=plan["domains"]
    ds.DOMAIN_ORDERS=plan["orders"]
    assert ds.TEST_FRACTION==.2 and len(ds.CLASSES)==65
    # The upstream implementation supplies its 7-way width as the second argument.
    import models
    assert runner.get_resnet18_PACS is models.get_resnet18_PACS
    original=models.GAPHead

    def shared_head(shape,width,*args,**kwargs):
        assert width==7 and tuple(shape)==(512,7,7)
        return original(shape,65,*args,**kwargs)

    models.GAPHead=shared_head
    assert cfg.pretrained and cfg.clip_grad_norm==1 and cfg.lr==5.e-5
    assert cfg.batch_size==32 and cfg.n_epochs==15
    assert not any(obj["enable"] for obj in (cfg.er,cfg.ewc,cfg.der_plus_plus))


def instrumented(loop):
    class Study(loop.Run):
        def build(self,model,cfg,saved_codebooks=None,task_id=0):
            op=super().build(model,cfg,saved_codebooks=saved_codebooks,task_id=task_id)
            if self.rule=="fogo":
                from fogo_config import get_fogo_config
                default=get_fogo_config(self.info["sequence"],has_reg=False,has_replay=False)
                assert all(cfg.fogo[k]==v for k,v in default.items())
                assert self.rates==[5.e-5,5.e-5,5.e-6]
            params=list(model.parameters())
            ids=tuple(map(id,params))
            if task_id==0:
                self.ids=ids
            assert ids==self.ids and all(p.is_cuda and p.requires_grad and p.dtype==torch.float32 for p in params)
            total=sum(p.numel() for p in params)
            assert len(params)==62 and total==11209857
            seen=[id(p) for g in op.param_groups for p in g["params"]]
            assert sorted(seen)==sorted(ids)
            head,bias=model.head.parameters()
            assert tuple(head.shape)==(65,512) and tuple(bias.shape)==(65,)
            group,=[j for j,g in enumerate(op.param_groups) if any(p is head for p in g["params"])]
            assert group==int(self.rule=="fogo")
            self.first_head=head.detach().clone()
            self.meta=dict(objects=len(params),params=total,head_group=group)
            step=op.step

            def update(*args,**kwargs):
                if self.calls==0:
                    with torch.no_grad():
                        norms=[torch.linalg.vector_norm(p.grad) for p in params]
                        self.meta.update(first_norm=float(torch.linalg.vector_norm(torch.stack(norms))),
                                         head_norm=float(torch.linalg.vector_norm(head.grad)))
                        assert 0<self.meta["first_norm"]<=1.001
                assert [g["lr"]for g in op.param_groups]==self.rates
                return step(*args,**kwargs)

            op.step=update
            return op

        def log(self,record,**kw):
            n=len(self.stages)
            super().log(record,**kw)
            if len(self.stages)>n:
                with torch.no_grad():
                    head=next(self.model.head.parameters())
                    motion=torch.linalg.vector_norm(head-self.first_head,dim=1)
                    self.stages[-1].update(**self.meta,rows_updated=int((motion>0).sum()),
                                           head_min_motion=float(motion.min()))
                    assert float(motion.min())>0

    return Study


def main():
    plan=validate()
    i=int(os.environ["ROW"])
    order,seed,arm=plan["jobs"][i]
    assert int(os.environ["DEVICE"])==plan["device"]==4 and torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(plan["memory_fraction"])
    uid=str(torch.cuda.get_device_properties(0).uuid).lower()
    assert uid==os.environ["CUDA_VISIBLE_DEVICES"].removeprefix("GPU-").lower()
    os.chdir(here)
    book=load(here/"data/index.json")
    sys.path.insert(0,str(archive))
    from visual_benchmark_v170 import trial as loop
    assert Path(loop.__file__).resolve().parent==archive
    dest=out/f"run-{i}.json"
    assert not dest.exists()
    loop.progress("begin",i)
    with open(os.devnull,"w") as silent,contextlib.redirect_stdout(silent):
        loop.configure("development")
        assert torch.get_num_threads()==1 and not torch.backends.cuda.matmul.allow_tf32
        run=instrumented(loop)([0,0,order,seed,int(arm!="fogo")],arm)
        run.byte_count=loop.tensor_bytes
        run.settings=plan
        default_init=loop.init

        def init(job,logger):
            cfg,module,runner=default_init(job,logger)
            adapt(cfg,module,runner,plan,book)
            cfg.optimizer="fogo" if arm=="fogo" else "adam"
            run.cfg=cfg
            return cfg,module,runner

        loop.init=init
        loop.Matrix=Instrument
        loop.describe=lambda task,job:describe(task,job,plan,book)
        result=run.run()
    result.update(row=i,version=380,dataset=plan["dataset"],profile="default" if arm=="fogo" else None)
    split,joint=hits(result)
    if i==1 or sum(split)!=joint:
        # After all optimization, with the final model unchanged. No data retained.
        result["readout_check"]=audit(run)
        loop.progress("readout",i,result["readout_check"])
        diag=result["readout_check"]
        flags=dict(matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                   conv_tf32=torch.backends.cudnn.allow_tf32,
                   deterministic=torch.backends.cudnn.deterministic,
                   native_within=diag["max_logit_error"]<=1.e-4*max(1.,diag["max_abs_logit"]))
        # These diagnostic passes never feed back to the optimizer or the reported scores.
        assert torch.backends.cudnn.enabled and not torch.backends.cudnn.benchmark
        with torch.backends.cudnn.flags(enabled=True,benchmark=False,deterministic=True,allow_tf32=False):
            assert not torch.backends.cudnn.allow_tf32
            flags["strict"]=audit(run)
        assert torch.backends.cudnn.allow_tf32==flags["conv_tf32"]
        flags["padded"]=audit(run,pad=True)
        result["precision_check"]=flags
        loop.progress("verification",i,flags)
    # Only the interrupted first execution had a separate recovery record.
    if i==1 and (out/"original-1.json").is_file():
        original=load(out/"original-1.json")
        repeat=out/"precision-1.json"
        with repeat.open("x") as f:
            f.write(json.dumps(result,allow_nan=False)+"\n")
        check_repeat(original,result)
        result={**original,"readout_check":result["readout_check"],
                "precision_check":result["precision_check"]}
    tmp=dest.with_suffix(".checked")
    tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
    verify(i,tmp,plan)
    tmp.replace(dest)
    loop.progress("done",i,round(result["elapsed"],2))


if __name__=="__main__":
    main()
