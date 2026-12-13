"""Maintain the same optimizer, weights, data, classifier and proposal rules as the paired control."""
import sys
from pathlib import Path
import torch
sys.path[:0]=[str(Path.cwd().parent),str(Path(__file__).resolve().parent)]
import cifar100_geometry_v94.run as original
from response_optimizer.temporal import DualStep
from response_optimizer.portfolio import Matched,build
from response_optimizer.carryover import join
from response_optimizer.state import revise


class Change:
    @torch.no_grad()
    def commit(self,*args):
        intervene=getattr(self,"n",0)<14 and self.model.fc.out_features>10
        if intervene:
            groups=[[p for p,_,j in self.anchor if j==k] for k in range(3)]
            proposal=[join(block) for block in groups]
        slow,log=super().commit(*args)
        if intervene:
            log["state"]=revise(self.optimizer,groups,proposal,log["a"],self.mode)
        del self.optimizer
        return slow,log


class Adaptive(Change,DualStep):
    pass


class Preset(Change,Matched):
    pass


class Wrap:
    def __init__(self,epoch):
        self.train_epoch=epoch

    def make(self,seq,model,panel,ids,base,arm):
        self.active=None
        if arm in ("adam","dual","offline","frozen"):
            return build(seq,arm,model,panel)
        args=model,panel,lambda:seq.train.batches(ids)
        if arm=="profiled":
            step=Preset(*args,model.fc.out_features//10-1,"offline")
            step.mode="project"
        else:
            step=Adaptive(*args)
            step.mode=arm
        self.active=step
        return step

    def epoch(self,model,opt,*args):
        if self.active is not None:
            assert self.active.model is model
            self.active.optimizer=opt
        return self.train_epoch(model,opt,*args)


def main():
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    wrap=Wrap(original.epoch)
    original.epoch=wrap.epoch
    try:
        original.main(wrap.make)
    finally:
        original.epoch=wrap.train_epoch


if __name__=="__main__":
    main()
