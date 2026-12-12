from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path.cwd().parent))
from response_optimizer.cifar import OUT,Images,Sequence
from response_optimizer.engine import train,numerical_bytes
from response_optimizer.stream import RecomputeStep


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    seq = Sequence(Images("train"),42)

    def factory(arm,model,panel):
        g = model.fc.out_features//10-1
        ctl = RecomputeStep(model,panel,lambda:seq.train.batches(seq.fit[g]))
        print("state",g+1,numerical_bytes(ctl,model),flush=True)
        return ctl

    train(seq,316100,"stream",OUT/"316100-stream.json",factory=factory)
