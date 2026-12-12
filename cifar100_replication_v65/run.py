"""Six fresh orders from the training split only."""
import json
import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path.cwd().parent))
from response_optimizer.portfolio import execute
from response_optimizer.cifar import OUT,Images,Sequence


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    config = json.loads((OUT/"lock.json").read_text())
    assert config["frozen"] and len(config["pairs"])==6
    training = Images("train")
    for i,(order,seed) in enumerate(config["pairs"]):
        execute(Sequence(training,order),seed,config["arms"],i,None,config["transports"])
