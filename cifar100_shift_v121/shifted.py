"""Common motion estimated only on this task's training inputs, in the previous coordinate system."""
import torch
from torch.nn import functional as F
from cifar100_deploy_v112.moments import Risk


class Moving(Risk):
    def __init__(self,head,source,labels,rule="move"):
        super().__init__(head,source,labels)
        if rule not in ("move","plain","stopped","equal","mirror"):
            raise ValueError(rule)
        self.rule=rule
        self.center=F.normalize(source.double(),dim=1).mean(0)

    def scores(self,z):
        original,(q,w,rho,leverage)=super().terms(z,detail=True)
        shift=z.mean(0)@q.T-self.center
        movement=shift.detach() if self.rule=="stopped" else shift
        offset=movement@w[:-1]
        n=self.old[-1,-1]
        mean_error=(self.old[-1]@w-self.cross[-1])/n
        delta=2.*(mean_error@offset)+offset.square().sum()
        moved=original[0]+delta
        if not torch.isfinite(moved):
            raise ArithmeticError("invalid shifted historical risk")
        return original,moved,shift,(q,w,rho,leverage)

    def terms(self,z,detach=False,detail=False):
        assert not detach
        values,predicted,_,meta=self.scores(z)
        result=values if self.rule=="plain" else torch.stack((predicted,values[1]))
        return (result,meta) if detail else result

    @torch.no_grad()
    def describe(self,x):
        old,predicted,shift,_=self.scores(F.normalize(x.double(),dim=1))
        return dict(plain=float(old[0]),move=float(predicted),length=float(shift.norm()))
