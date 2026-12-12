"""Dev only, attach a read-only obstruction counter to the deployed heads."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd().parent))
from response_optimizer import engine
from response_optimizer.portfolio import build
from response_optimizer.cifar import Images,Sequence,OUT,record,score
from audit import audit
import torch


def summarize(z,y):
    row=score(z,y)
    if len(row)>1:
        logs.append(audit(z.cpu().numpy(),y.cpu().numpy()))
    return row


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    seq=Sequence(Images("train"),42)
    assert seq.split=="development"
    logs=[]
    engine.score=summarize
    engine.train(seq,316100,"dual",OUT/"316100-dual.json",
                 factory=lambda *args:build(seq,*args),transports=("within","whole"))
    assert len(logs)==36
    record("bounds.json",{k:logs[j::4] for j,k in enumerate(("unit","within","whole","raw"))})
