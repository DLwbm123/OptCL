from pathlib import Path
import sys
import json
import torch
sys.path.insert(0,str(Path.cwd().parent))
from response_optimizer.cifar import OUT,Images,Sequence
from response_optimizer.engine import train,controller
from response_optimizer.temporal import DualStep
from response_optimizer.frame import FrameStep


def build(arm,model,panel,seq):
    j = model.fc.out_features//10-1
    ids = seq.fit[j]
    loader = lambda:seq.train.batches(ids)
    labels = seq.lut[seq.train.y[ids]]
    if arm=="dual":
        return DualStep(model,panel,loader)
    if arm in ("frame","total","still"):
        ctl = FrameStep(model,panel,loader,None if arm=="total" else labels)
        ctl.expose = arm!="still"
        return ctl
    return controller(arm,model,panel)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    seq = Sequence(Images("train"),42)
    factory = lambda arm,model,panel: build(arm,model,panel,seq)
    for arm in ("dual","frame","total","still"):
        path = OUT/f"316100-{arm}.json"
        if not path.exists() or len(json.loads(path.read_text())["stages"])<10:
            train(seq,316100,arm,path,factory=factory,transports=("within","whole","split"))
        if arm=="dual":
            ref = json.loads((OUT.parent/"cifar100_transport_v62/316100-dual.json").read_text())
            got = json.loads(path.read_text())
            assert all(got["matrices"][h]==ref["matrices"][h] for h in ("raw","unit","within","whole"))
