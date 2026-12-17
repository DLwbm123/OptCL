"""Gate the actual representable matrix at the bound, before committing to the parameter."""
from pathlib import Path
import sys
import torch

prior=Path(__file__).resolve().parent.parent/"matrix_trace_sketch_v216"
sys.path.insert(0,str(prior))
from trace_rule import Block as Original,Grouped as Base,inner


def filter_step(w,trial,ratio):
    return torch.where((ratio>1.).view(-1,1,1),w,trial)


class Block(Original):
    @torch.no_grad()
    def __init__(self,w,mode,batches,prior=None):
        super().__init__(w,mode,batches,prior)
        self.safe=w.new_zeros(())
        self.counts=w.new_zeros(5,dtype=torch.float64)

    @torch.no_grad()
    def update(self,w,g,lr,base,rms):
        trial,stats=super().update(w,g,lr,base,rms)
        if stats is None:
            return trial,None
        size=lr/base*rms*w[0].numel()**.5
        raw=self.price.flatten()*stats[:,-1]/size**2
        blocked=raw>1.
        result=filter_step(w,trial,raw)
        actual=result-w
        move=2*inner(self.residual(w),actual)+inner(self.apply(actual),actual)
        observed=self.price.flatten()*move.flatten()/size**2
        self.safe.copy_(torch.maximum(self.safe,(observed-1.).amax()))
        work=stats[:,4].double()*size
        self.counts.add_(torch.stack((torch.ones_like(work).sum(),blocked.double().sum(),
                                     (raw>=1.01).double().sum(),(work*blocked).sum(),work.sum())))
        stats[:,4]=-inner(g,actual).flatten()/size
        stats[:,-1]=move.flatten()
        return result,stats


class Grouped(Base):
    block=Block
