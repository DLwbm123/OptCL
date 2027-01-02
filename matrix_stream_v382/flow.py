"""A single optimizer object across all four domains, with read-only logging."""
import contextlib
import json
import os
from pathlib import Path
import sys
import torch
from matrix_stream_v382.records import archive, office, sizes, hits, load

sys.path.insert(0,str(office.here))
from matrix_independent_v380.study import adapt, describe
from matrix_stream_v382.readout import audit


def train(plan,i,out,verify,instrument):
    d,o,s,a=plan["jobs"][i]
    assert int(os.environ["DEVICE"])==plan["device"]==4 and torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(plan["memory_fraction"])
    uid=str(torch.cuda.get_device_properties(0).uuid).lower()
    assert uid==os.environ["CUDA_VISIBLE_DEVICES"].removeprefix("GPU-").lower()
    os.chdir(office.here if d=="Office-Home" else archive)
    book=load(Path("data/index.json"))
    assert len(book["labels"])==sizes[d][0]
    sys.path.insert(0,str(archive))
    from visual_benchmark_v170 import trial as loop
    assert Path(loop.__file__).resolve().parent==archive
    dest=out/f"run-{i}.json"
    assert not dest.exists()
    loop.progress("begin",i)
    with open(os.devnull,"w") as silent,contextlib.redirect_stdout(silent):
        loop.configure("development")
        assert torch.get_num_threads()==1 and not torch.backends.cuda.matmul.allow_tf32
        run=loop.Run([0,0,o,s,1],a)
        run.byte_count=loop.tensor_bytes
        run.settings=plan
        run.dataset=d
        default_init=loop.init

        def init(job,logger):
            cfg,module,runner=default_init(job,logger)
            if d=="Office-Home":
                prev=office.validate()
                adapt(cfg,module,runner,prev,book)
                loop.describe=lambda task,job:describe(task,job,prev,book)
            assert cfg.lr==5.e-5 and cfg.pretrained and cfg.n_epochs==15
            assert cfg.batch_size==32 and cfg.clip_grad_norm==1
            # This neutral dispatch value suppresses upstream task hooks.
            # The instrument invokes the real optimizer factory separately.
            assert cfg.optimizer=="matrix"
            run.cfg=cfg
            return cfg,module,runner

        loop.init=init
        loop.Matrix=instrument
        result=run.run()
    result.update(row=i,version=plan["version"],dataset=d,profile=run.profile)
    tmp=dest.with_suffix(".checked")
    tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
    split,joint=hits(result)
    if sum(split)!=joint:
        diag=audit(run)
        result["readout_check"]=diag
        flags=dict(matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                   conv_tf32=torch.backends.cudnn.allow_tf32,
                   deterministic=torch.backends.cudnn.deterministic,
                   native_within=diag["max_logit_error"]<=1.e-4*max(1.,diag["max_abs_logit"]))
        with torch.backends.cudnn.flags(enabled=True,benchmark=False,deterministic=True,allow_tf32=False):
            flags["strict"]=audit(run)
        flags["padded"]=audit(run,pad=True)
        result["precision_check"]=flags
        tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
    verify(i,tmp,plan)
    tmp.replace(dest)
    loop.progress("done",i,round(result["elapsed"],2))


class Instrument:
    """The trainer requests an optimizer each domain. Only the wrapper is new."""
    def __init__(self,model,task,run,stage,book):
        assert book is None and stage==len(run.stages)
        self.run=run
        self.model=model
        self.ps=list(model.parameters())
        params=sum(p.numel() for p in self.ps)
        width,_,_,_,n=sizes[run.dataset]
        assert len(self.ps)==62 and params==n
        assert all(p.is_cuda and p.requires_grad and p.dtype==torch.float32 for p in self.ps)
        if not stage:
            run.ids=list(map(id,self.ps))
            run.core=self.create(model,run)
        assert run.ids==list(map(id,self.ps))
        self.core=run.core
        self.param_groups=self.core.param_groups
        seen=[id(p) for g in self.param_groups for p in g["params"]]
        assert sorted(seen)==sorted(run.ids)
        self.head,bias=model.head.parameters()
        assert tuple(self.head.shape)==(width,512) and tuple(bias.shape)==(width,)
        group,=[j for j,g in enumerate(self.param_groups) if any(v is self.head for v in g["params"])]
        self.before=self.head.detach().clone()
        self.meta=dict(params=params,objects=len(seen),head_group=group)
        self.start=sum(t["steps"] for t in run.stages)
        self.begin(stage)

    def begin(self,stage):
        pass

    def zero_grad(self):
        self.core.zero_grad()

    def step(self):
        if self.run.calls==0:
            with torch.no_grad():
                norms=[torch.linalg.vector_norm(p.grad) for p in self.ps]
                self.meta.update(first_norm=float(torch.linalg.vector_norm(torch.stack(norms))),
                                 head_norm=float(torch.linalg.vector_norm(self.head.grad)))
                assert 0<self.meta["first_norm"]<=1.001
        assert [g["lr"] for g in self.param_groups]==self.run.rates
        return self.core.step()

    @torch.no_grad()
    def finish(self):
        assert list(map(id,self.model.parameters()))==self.run.ids
        end=self.start+self.run.calls
        motion=torch.linalg.vector_norm(self.head-self.before,dim=1)
        assert float(motion.min())>0
        return dict(**self.meta,start_step=self.start,end_step=end,updated=int((motion>0).sum()),
                    **self.observe(end))
