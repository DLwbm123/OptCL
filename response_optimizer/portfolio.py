"""Trajectory factory shared by the independent paired run and official evaluation."""
from pathlib import Path
import json
import torch
from .cifar import OUT, Images, Sequence
from .engine import train,controller,BlockStep
from .stream import RecomputeStep
from .frame import FrameStep
from .temporal import DualStep
from .upstream import load
from cifar100_readouts_v49.run import Ablate

PROFILE = json.loads((OUT.parent/"cifar100_schedule_v52/schedule.json").read_text())
MEAN_EXPOSURE = 0.43400872001718477


class Scheduled(BlockStep):
    def __init__(self,model,panel,group):
        profile = PROFILE[int(group>0)]
        self.rules = iter(profile)
        super().__init__(model,panel,fixed=profile[0])

    def commit(self,candidate,logits,measure,points):
        self.fixed = next(self.rules)
        return super().commit(candidate,logits,measure,points)


class Matched(DualStep):
    """Factorial control with fixed long-term rates, a fixed residual, or both."""
    def __init__(self,model,panel,loader,group,arm):
        super().__init__(model,panel,loader)
        self.rules = PROFILE[int(group>0)] if arm!="static" else None
        self.exposure = MEAN_EXPOSURE if arm!="hybrid" else None

    def proposal(self,candidate):
        need_ray = self.exposure is None and getattr(self,"n",0)==14
        if self.rules is not None and not need_ray:
            return None
        return super().proposal(candidate)

    def allocation(self,points):
        if self.rules is None:
            return super().allocation(points)
        a = self.rules[self.n-1]
        return a,None,dict(a=a)


def build(seq,arm,model,panel):
    g = model.fc.out_features//10-1
    ids = seq.fit[g]
    labels = seq.lut[seq.train.y[ids]]
    loader = lambda:seq.train.batches(ids)
    if arm in ("block","lifted","noold"):
        return RecomputeStep(model,panel,loader,risk=arm!="noold")
    if arm in ("frame","total","still"):
        ctl = FrameStep(model,panel,loader,None if arm=="total" else labels)
        ctl.expose = arm!="still"
        return ctl
    if arm=="dual":
        return DualStep(model,panel,loader)
    if arm in ("frontier","axes"):
        from .frontier import FrontierStep
        return FrontierStep(model,panel,loader,arm=="axes")
    if arm in ("prior","matchednorm","keeprows"):
        from .prior import PriorStep
        step = PriorStep(model,panel,loader)
        step.mode = arm
        return step
    if arm in ("history","free"):
        from .history import HistoryStep
        return HistoryStep(model,panel,loader,arm=="free")
    if arm in ("static","hybrid","offline"):
        return Matched(model,panel,loader,g,arm)
    if arm in ("coherent","target","paired"):
        from .orbit import OrbitStep,Mirror
        def two_views():
            yield from loader()
            yield from Mirror(seq.train).batches(ids)
        return OrbitStep(model,panel,two_views,arm)
    if arm=="profile":
        return Scheduled(model,panel,g)
    if arm in ("label","retract"):
        return Ablate(model,panel,arm,labels-10*g)
    return controller(arm,model,panel)


def execute(seq,seed,arms,offset,reference,transports,trace_objective=False):
    def factory(arm,model,panel):
        step = build(seq,arm,model,panel)
        if trace_objective and arm in ("dual","block","lifted","prior","frontier"):
            step.trace_objective = True
        return step
    i = offset%len(arms)
    for arm in arms[i:]+arms[:i]:
        path = OUT/f"{seed}-{arm}.json"
        if path.exists():
            data = json.loads(path.read_text())
            assert (data["order"],data["seed"],data["arm"],data["split"])==(seq.order,seed,arm,seq.split)
            if len(data["stages"])==10:
                assert set(data["matrices"])==set(transports)|{"unit"}|({"raw"} if arm!="frozen" else set())
                if seq.split=="official":
                    assert set(data["audit"])==set(data["matrices"])
                continue
        train(seq,seed,arm,path,reference,factory,transports)
