from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path.cwd().parent))
from response_optimizer.portfolio import execute
from response_optimizer.cifar import Images,Sequence


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    execute(Sequence(Images("train"),42),316100,["prior","matchednorm","keeprows"],0,None,["within","whole"])
