import sys
from pathlib import Path
import torch
sys.path[:0]=[str(Path.cwd().parent),str(Path(__file__).resolve().parent)]
from cifar100_geometry_v94.run import main
from control import factory

if __name__=="__main__":
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    main(factory)
