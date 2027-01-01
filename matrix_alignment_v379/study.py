"""Run the pinned 224-pixel trainer with a new or continuing optimization state."""
import contextlib
import json
import math
import os
from pathlib import Path
import sys

import torch
from check import archive, validate, verify, out

here=Path(__file__).resolve().parent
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
    """Only the existing trainer owns task IDs. Both continuous rules receive none."""

    def __init__(self,model,task,run,stage,book):
        assert run.rule in ("response","restart","continuous") and book is None
        self.state=run
        self.model=model
        self.params=list(model.parameters())
        assert all(p.is_cuda and p.dtype==torch.float32 and p.requires_grad for p in self.params)
        assert len(self.params)==62 and sum(p.numel() for p in self.params)==11180103
        if stage==0:
            run.ids=tuple(map(id,self.params))
        assert tuple(map(id,self.params))==run.ids
        if stage==0 or run.rule=="restart":
            if run.rule=="response":
                run.core=ResponseAdam(self.params,lr=run.cfg.lr)
            else:
                run.core=run.process(model,run.cfg,saved_codebooks=None,task_id=stage)
                assert type(run.core) is torch.optim.Adam
            assert not run.core.state
        self.core=run.core
        self.param_groups=self.core.param_groups
        assert len(self.param_groups)==1
        g=self.param_groups[0]
        assert tuple(map(id,g["params"]))==run.ids
        assert g["lr"]==5.e-5 and g["betas"]==(.9,.999) and g["weight_decay"]==0 and g["eps"]==1.e-8
        if run.rule=="response":
            assert g["gain"]==run.settings["gain"] and g["seed"]==0
        self.start=adam_steps(self.core,self.params)
        assert self.start==(0 if run.rule=="restart" else sum(t["steps"]for t in run.stages))
        self.calls=0
        self.observed=None

    def zero_grad(self):
        self.core.zero_grad()

    @torch.no_grad()
    def step(self):
        if not self.calls:
            norms=[torch.linalg.vector_norm(p.grad) for p in self.params]
            self.observed=float(torch.linalg.vector_norm(torch.stack(norms)))
            assert 0<self.observed<1.001
        assert self.param_groups[0]["lr"]==self.state.settings["lr"]
        self.calls+=1
        return self.core.step()

    @torch.no_grad()
    def finish(self):
        assert self.calls==self.state.calls
        end=adam_steps(self.core,self.params)
        assert end==self.start+self.calls
        assert tuple(map(id,self.model.parameters()))==self.state.ids
        tick=self.param_groups[0].get("tick")
        gram=0.
        if self.state.rule=="response":
            assert tick==end
            gram=gram_error(self.core)
            assert 0<=gram<.001
        return dict(start_step=self.start,end_step=end,tick=tick,first_norm=self.observed,
                    objects=len(self.params),params=sum(x.numel() for x in self.params),
                    history=self.state.byte_count(self.core.state),gram=gram)


def main():
    plan=validate()
    i=int(os.environ["ROW"])
    order,seed,arm=plan["jobs"][i]
    assert int(os.environ["DEVICE"])==plan["device"]==4 and torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(plan["memory_fraction"])
    uid=str(torch.cuda.get_device_properties(0).uuid).lower()
    assert uid==os.environ["CUDA_VISIBLE_DEVICES"].removeprefix("GPU-").lower()
    os.chdir(archive)
    sys.path.insert(0,str(archive))
    from visual_benchmark_v170 import trial as loop
    assert Path(loop.__file__).resolve().parent==archive
    dest=out/f"run-{i}.json"
    assert not dest.exists()
    loop.progress("begin",i)
    with open(os.devnull,"w") as silent,contextlib.redirect_stdout(silent):
        loop.configure("development")
        assert torch.get_num_threads()==1 and not torch.backends.cuda.matmul.allow_tf32
        run=loop.Run([0,0,order,seed,1],arm)
        run.byte_count=loop.tensor_bytes
        run.settings=plan
        default_init=loop.init
        def init(job,logger):
            cfg,module,runner=default_init(job,logger)
            assert cfg.lr==plan["lr"] and cfg.batch_size==32 and cfg.n_epochs==15
            # Keep the author's Adam branch for all trainer-side checks and logging.
            cfg.optimizer="adam"
            run.cfg=cfg
            return cfg,module,runner
        loop.init=init
        loop.Matrix=Instrument
        result=run.run()
    result.update(row=i,version=379)
    tmp=dest.with_suffix(".part")
    tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
    verify(i,tmp,plan)
    tmp.replace(dest)
    loop.progress("done",i,round(result["elapsed"],2))


if __name__=="__main__":
    main()
