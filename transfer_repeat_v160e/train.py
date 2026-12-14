"""Recheck repeated full-radius rotations on new trajectories and frozen references."""
from pathlib import Path
import gc
import runpy
import sys
import torch
from directions import policy

root=Path(__file__).resolve().parents[1]
prev=root/"transfer_stable_v160c"
sys.path.insert(0,str(prev))
paired=runpy.run_path(str(root/"transfer_replication_v160b"/"train.py"))
iterative=runpy.run_path(str(prev/"train.py"))
assert paired["study"]["memory"] is iterative["memory"]


def choose(t,sketch,fixed,ids,old,new,cfg):
    stamps=iterative["choose"](t,sketch,fixed,ids,old,new,cfg,policy=policy())
    steps=stamps["steps"]
    path=steps["plain"]["history"]
    for name in ("bridge","two","fixed"):
        count=2 if name=="two" else 1
        hist=steps[name]["history"]
        assert len(hist)>=min(count,len(path))
        for p,q in zip(path[:count],hist[:count]):
            assert p["trials"]==q["trials"] and p["proof"]==q["proof"]
    return stamps


def run(i,cfg):
    if (i-1)%3<2:
        paired["compare"](i,cfg)
        gc.collect()
        torch.cuda.empty_cache()
    return paired["study"]["run"](i,cfg,selector=choose)


if __name__=="__main__":
    paired["source"]["execute"](run)
