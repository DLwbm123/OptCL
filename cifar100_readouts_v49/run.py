"""Companion comparisons with a common analytic head."""
import json
from pathlib import Path
import sys
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path.cwd().parent))
from response_optimizer.engine import train, BlockStep, MEAN_BLOCKS, controller
from response_optimizer.cifar import OUT, Sequence, Images
from response_optimizer.step import contrast
from response_optimizer.upstream import load


class Ablate(BlockStep):
    def __init__(self, model, panel, arm, y):
        super().__init__(model,panel,fixed=MEAN_BLOCKS)
        self.arm = arm
        self.y = y

    @torch.no_grad()
    def commit(self, candidate, logits, measure, points):
        if self.arm=="retract":
            for p,p0,j in self.anchor:
                p.lerp_(p0,1.-self.fixed[j])
            return measure(),dict(a=list(self.fixed))
        target = contrast(F.one_hot(self.y,10).float())
        target.mul_(contrast(logits[:,-10:]).norm()/target.norm())
        return super().commit(candidate,target,measure,points)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    ref = load()
    seq = Sequence(Images("train"),42)

    def factory(arm,model,panel):
        if arm not in ("label","retract"):
            return controller(arm,model,panel)
        g = model.fc.out_features//10 - 1
        y = seq.lut[seq.train.y[seq.fit[g]]]-g*10
        return Ablate(model,panel,arm,y)

    for arm in ("retract","label","muon","fogo"):
        path = OUT/f"316100-{arm}.json"
        if not path.exists() or len(json.loads(path.read_text())["stages"])<10:
            train(seq,316100,arm,path,ref,factory)
