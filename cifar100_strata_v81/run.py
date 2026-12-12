"""Only the pre-existing training file is eligible here."""
from pathlib import Path
import sys
import torch
root = Path.cwd().parent
sys.path[:0]=[str(root),str(Path(__file__).resolve().parent)]
from response_optimizer.engine import train
from response_optimizer.cifar import OUT,Images,Sequence
from strata import StrataStep


def factory(arm,model,panel):
    ids=sequence.fit[model.fc.out_features//10-1]
    step=StrataStep(model,panel,lambda:sequence.train.batches(ids))
    step.mode=arm
    return step


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    sequence=Sequence(Images("train"),42)
    for mode in ("strata","pooled","line"):
        train(sequence,316100,mode,OUT/f"316100-{mode}.json",factory=factory,transports=("within","whole"))
