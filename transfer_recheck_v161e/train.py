"""Replicate the frozen direction policy on new orders, with a separate visual reference."""
import gc
import runpy
import sys
from pathlib import Path
import torch

root=Path(__file__).resolve().parents[1]
src=root/"transfer_backward_v161d"
sys.path.insert(0,str(src))
prior=runpy.run_path(str(src/"train.py"))
paired=runpy.run_path(str(root/"transfer_replication_v160b"/"train.py"))
assert prior["study"]["memory"] is paired["study"]["memory"]


def run(i,cfg):
    if (i-1)%3<2:
        paired["compare"](i,cfg)
        gc.collect()
        torch.cuda.empty_cache()
    return prior["run"](i,cfg)


if __name__=="__main__":
    paired["source"]["execute"](run)
