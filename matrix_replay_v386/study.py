"""Only the trainer owns DER++ buffer state and evaluates replay losses."""
import contextlib
import json
import os
import sys
from pathlib import Path
import torch
from batches import FinalBatches
from records import archive, here, out, validate, verify
sys.path.insert(0,str(here.parent))
from matrix_balanced_v375.response_adam import ResponseAdam
from matrix_probe_v364.optimizer import gram_error


def clock(opt,ps):
    if not opt.state:
        return 0
    steps={int(opt.state[p]["step"]) for p in ps}
    assert len(steps)==1
    return steps.pop()


class Instrument:
    def __init__(self,model,task,run,stage,book):
        assert book is None and run.rule in ("continuous","restart","response")
        self.run=run
        self.model=model
        self.ps=list(model.parameters())
        ids=list(map(id,self.ps))
        if stage==0:
            run.ids=ids
        assert run.ids==ids
        if stage==0 or run.rule=="restart":
            if run.rule=="response":
                run.core=ResponseAdam(self.ps,lr=.002)
                assert run.core.param_groups[0]["gain"]==run.settings["gain"]
            else:
                run.core=run.process(model,run.cfg,saved_codebooks=None,task_id=stage)
                assert type(run.core) is torch.optim.Adam
            assert not run.core.state
        self.core=run.core
        self.param_groups=self.core.param_groups
        g,=self.param_groups
        assert g["lr"]==.002 and g["betas"]==(.9,.999) and g["eps"]==1.e-8 and not g["weight_decay"]
        assert list(map(id,g["params"]))==ids and all(
            x.dtype==torch.float32 and x.is_cuda and x.requires_grad for x in self.ps)
        self.start=clock(self.core,self.ps)
        assert self.start==(0 if run.rule=="restart" else stage*1580)
        candidates=[x for x in model.head.parameters() if x.ndim==2 and x.shape[0]==10]
        self.head,=candidates
        self.before=self.head.detach().clone()
        self.low=self.main=0
        self.meta={}

    def zero_grad(self):
        self.core.zero_grad()

    def step(self):
        lr=self.param_groups[0]["lr"]
        assert lr==(.001 if self.run.calls<79 else .002)
        self.low+=int(lr==.001)
        self.main+=int(lr==.002)
        if self.run.calls==0:
            for key,sub in [("backbone_grad",self.model.backbone),("head_grad",self.model.head)]:
                norms=[torch.linalg.vector_norm(x.grad) for x in sub.parameters()]
                self.meta[key]=float(torch.linalg.vector_norm(torch.stack(norms)))
        return self.core.step()

    @torch.no_grad()
    def finish(self):
        end=clock(self.core,self.ps)
        assert end==self.start+self.run.calls
        movement=torch.linalg.vector_norm(self.head-self.before,dim=1)
        gram=gram_error(self.core) if self.run.rule=="response" else 0.
        return dict(**self.meta,start_step=self.start,end_step=end,tick=self.param_groups[0].get("tick"),
                    low_rate=self.low,main_rate=self.main,updated=int((movement>0).sum()),
                    objects=len(self.ps),params=sum(x.numel() for x in self.ps),
                    history=self.run.byte_count(self.core.state),gram=gram)


def main():
    plan=validate()
    i=int(os.environ["ROW"])
    s,a=plan["jobs"][i]
    assert int(os.environ["DEVICE"])==plan["device"]==4 and torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(plan["memory_fraction"])
    assert str(torch.cuda.get_device_properties(0).uuid).lower()==os.environ["CUDA_VISIBLE_DEVICES"].removeprefix("GPU-").lower()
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
        replay=[]

        class Record(loop.Run):
            def build(self,model,cfg,saved_codebooks=None,task_id=0):
                obj=super().build(model,cfg,saved_codebooks,task_id)
                if task_id==4:
                    self.observer=FinalBatches(self)
                return obj

            def log(self,record,**kw):
                count=len(self.stages)
                super().log(record,**kw)
                if len(self.stages)>count:
                    wrapper,=replay
                    b=wrapper.buffer
                    self.stages[-1].update(seen=b._n_seen,buffer=len(b),
                        buffer_bytes=loop.tensor_bytes(b._data),replay_calls=wrapper.number)

        run=Record([1,3,0,s,1],a)
        run.byte_count=loop.tensor_bytes
        run.settings=plan
        orig=loop.init

        def init(job,logger):
            cfg,module,runner=orig(job,logger)
            assert cfg.lr==.002 and cfg.n_epochs==20 and cfg.batch_size==128 and cfg.clip_grad_norm==2.
            assert all(cfg.der_plus_plus[k]==v for k,v in plan["derpp"].items())
            cfg.optimizer="adam"
            run.cfg=cfg

            class Observed(runner.DERPlusPlus):
                def __init__(self,*args,**kwargs):
                    super().__init__(*args,**kwargs)
                    assert (self.buffer.capacity,self.replay_batch_size,self.alpha,self.beta,
                            self.temperature)==(200,16,.25,.25,2.)
                    self.number=0
                    replay.append(self)

                def replay_loss(self,*args,**kwargs):
                    self.number+=1
                    return super().replay_loss(*args,**kwargs)

            runner.DERPlusPlus=Observed
            original_metrics=runner.compute_cl_metrics

            def observe_metrics(matrix,best):
                if len(matrix)==5:
                    run.last_best=float(best[4])
                return original_metrics(matrix,best)

            runner.compute_cl_metrics=observe_metrics
            return cfg,module,runner

        loop.init=init
        loop.Matrix=Instrument
        result=run.run()
    result.update(row=i,version=386,last_best=run.last_best,batching=run.observer.counts())
    tmp=dest.with_suffix(".checked")
    tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
    verify(i,tmp,plan)
    tmp.replace(dest)
    loop.progress("done",i,round(result["elapsed"],2))


if __name__=="__main__":
    main()
