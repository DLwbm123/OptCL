"""Keep the v380 data path and optimizer, replacing only the network."""
import contextlib
import json
import os
from pathlib import Path
import sys
import torch
from records import here, office, out, archive, load, hits, verify, validate
from network import Tiny
sys.path.insert(0,str(office.here))
from matrix_independent_v380.study import Instrument, adapt, describe
from matrix_independent_v380.readout import audit


class Transfer(Instrument):
    def __init__(self,model,task,run,stage,book):
        super().__init__(model,task,run,stage,book)
        ids=list(map(id,self.ps))
        if not stage:
            run.ids=ids
        assert run.ids==ids and ids==list(map(id,self.param_groups[0]["params"]))
        assert all(p.is_cuda and p.requires_grad and p.dtype==torch.float32 for p in self.ps)
        self.head=model.head.weight
        self.before=self.head.detach().clone()
        self.meta=dict(objects=len(ids),params=sum(p.numel() for p in self.ps))

    def step(self):
        if self.run.calls==0:
            with torch.no_grad():
                norms=[torch.linalg.vector_norm(p.grad) for p in self.ps]
                self.meta.update(first_norm=float(torch.linalg.vector_norm(torch.stack(norms))),
                                 head_norm=float(torch.linalg.vector_norm(self.head.grad)))
        assert self.param_groups[0]["lr"]==.00005
        return super().step()

    @torch.no_grad()
    def finish(self):
        motion=torch.linalg.vector_norm(self.head-self.before,dim=1)
        return dict(**super().finish(),**self.meta,updated=int((motion>0).sum()))


def main():
    plan=validate()
    i=int(os.environ["ROW"])
    o,s,arm=plan["jobs"][i]
    assert int(os.environ["DEVICE"])==plan["device"]==4 and torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(plan["memory_fraction"])
    uid=str(torch.cuda.get_device_properties(0).uuid).lower()
    assert uid==os.environ["CUDA_VISIBLE_DEVICES"].removeprefix("GPU-").lower()
    os.chdir(office.here)
    book=load(Path("data/index.json"))
    sys.path.insert(0,str(archive))
    from visual_benchmark_v170 import trial as loop
    assert Path(loop.__file__).resolve().parent==archive
    dest=out/f"run-{i}.json"
    assert not dest.exists()
    loop.progress("begin",i)
    with open(os.devnull,"w") as silent,contextlib.redirect_stdout(silent):
        loop.configure("development")
        torch.backends.mha.set_fastpath_enabled(False)
        assert torch.get_num_threads()==1 and not torch.backends.cuda.matmul.allow_tf32
        run=loop.Run([0,0,o,s,1],arm)
        run.byte_count=loop.tensor_bytes
        run.settings=plan
        default_init=loop.init

        def init(job,logger):
            cfg,module,runner=default_init(job,logger)
            adapt(cfg,module,runner,plan,book)
            runner.build_model=lambda cfg:Tiny()
            cfg.optimizer="adam"
            run.cfg=cfg
            return cfg,module,runner

        loop.init=init
        loop.Matrix=Transfer
        loop.describe=lambda task,job:describe(task,job,plan,book)
        result=run.run()
        assert isinstance(run.model,Tiny)
    result.update(row=i,version=384,dataset=plan["dataset"],model=plan["model"])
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


if __name__=="__main__":
    main()
