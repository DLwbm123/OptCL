"""Additional Office-Home runs. Use the earlier training and split implementation."""
import contextlib
import json
import os
from pathlib import Path
import sys
import torch
from records import archive, here, load, out, validate, verify, hits, prior

sys.path.insert(0,str(prior.here))
from matrix_independent_v380.study import adam_steps, describe, adapt, instrumented
from matrix_independent_v380.readout import audit
from matrix_balanced_v375.optimizer import Control
from matrix_balanced_v375.response_adam import ResponseAdam
from matrix_probe_v364.optimizer import gram_error


class Instrument:
    """Optimizer lifetime only. No access to labels, activations or future data."""

    def __init__(self,model,task,run,stage,book):
        assert run.rule in ("response","sign","reset","continuous") and book is None
        self.run=run
        self.ps=list(model.parameters())
        if stage==0:
            if run.rule=="response":
                run.core=ResponseAdam(self.ps,lr=run.cfg.lr)
            elif run.rule in ("sign","reset"):
                run.core=Control(self.ps,run.rule,dict(lr_adam=run.cfg.lr,
                                 constant=run.settings["gain"],primary="identity"))
                assert run.core.param_groups[0]["mode"]==run.rule
            else:
                run.core=run.process(model,run.cfg,saved_codebooks=None,task_id=stage)
                assert type(run.core) is torch.optim.Adam
            assert not run.core.state
        self.core=run.core
        self.param_groups=self.core.param_groups
        assert len(self.param_groups)==1
        g=self.param_groups[0]
        assert g["lr"]==5.e-5 and g["betas"]==(.9,.999) and g["weight_decay"]==0 and g["eps"]==1.e-8
        if run.rule!="continuous":
            assert g["gain"]==run.settings["gain"] and g["seed"]==0
        self.start=adam_steps(self.core,self.ps)
        assert self.start==sum(t["steps"] for t in run.stages)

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
        if self.run.rule!="continuous":
            assert tick==end
            gram=gram_error(self.core)
            assert 0<=gram<.001
        return dict(start_step=self.start,end_step=end,tick=tick,
                    history=self.run.byte_count(self.core.state),gram=gram)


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
    result.update(row=i,version=381,dataset=plan["dataset"],profile="default" if arm=="fogo" else None)
    split,joint=hits(result)
    if arm in ("sign","reset"):
        result["control"]=run.core.param_groups[0]["mode"]
    if sum(split)!=joint:
        dest.with_suffix(".pending").write_text(json.dumps(result,allow_nan=False)+"\n")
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
    tmp=dest.with_suffix(".checked")
    tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
    verify(i,tmp,plan)
    tmp.replace(dest)
    loop.progress("done",i,round(result["elapsed"],2))


if __name__=="__main__":
    main()
