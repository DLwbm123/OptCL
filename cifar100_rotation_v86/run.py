from pathlib import Path
import sys
import torch
root=Path.cwd().parent
sys.path[:0]=[str(root),str(Path(__file__).resolve().parent)]
from response_optimizer.engine import train
from response_optimizer.cifar import OUT,Images,Sequence
from guided import Guided,JointReadout


def trial(seq,seed,arm):
    bank=JointReadout(512,100,"cuda")

    def build(mode,model,panel):
        indices=seq.fit[model.fc.out_features//10-1]
        labels=seq.lut[seq.train.y[indices]]
        return Guided(model,panel,lambda:seq.train.batches(indices),labels,bank,mode,seq.steps)
    assert seq.split=="development"
    train(seq,seed,arm,OUT/f"{seed}-{arm}.json",factory=build,transports=("within","whole"))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    seq=Sequence(Images("train"),42)
    retry=(OUT/"recheck").exists()
    if retry:
        from recover import install
        install()
    for mode in (("direct",) if retry else ("midpoint","local","direct")):
        trial(seq,316100,mode)
