"""Read-only measurement of the stale part of each next epoch's Adam step."""
from pathlib import Path
import sys
import torch
sys.path[:0]=[str(Path.cwd().parent),str(Path(__file__).resolve().parent)]
import cifar100_geometry_v94.run as original
from response_optimizer.temporal import DualStep
from response_optimizer.carryover import Observe, join


class Trace(DualStep):
    previous=None

    @torch.no_grad()
    def commit(self,*args):
        blocks=[[p for p,_,j in self.anchor if j==k] for k in range(3)]
        audit=self.previous.finish(self.optimizer) if self.previous else None
        self.previous=None
        if getattr(self,"n",0)<14:
            proposed=join([p for block in blocks for p in block])
        slow,log=super().commit(*args)
        if audit is not None:
            log["carry"]=audit
        if self.n<15:
            self.previous=Observe(blocks,self.optimizer,proposed,log["a"])
        del self.optimizer
        return slow,log


class Attach:
    def __init__(self,epoch):
        self.train_epoch=epoch

    def make(self,seq,model,panel,ids,base,arm):
        assert arm=="dual"
        self.active=Trace(model,panel,lambda:seq.train.batches(ids))
        return self.active

    def epoch(self,model,opt,*args):
        ctl=self.active
        assert model is ctl.model
        ctl.optimizer=opt
        if ctl.previous is None:
            return self.train_epoch(model,opt,*args)
        with opt.register_step_post_hook(ctl.previous.step):
            return self.train_epoch(model,opt,*args)


if __name__=="__main__":
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    attach=Attach(original.epoch)
    original.epoch=attach.epoch
    try:
        original.main(attach.make)
    finally:
        original.epoch=attach.train_epoch
