"""Validate matched optimizer selection in both additional settings."""
from pathlib import Path
import sys
import torch
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from optimizer import choose,RowDual,AdaptiveMetric
from matrix_transfer_v231.study import read
torch.set_num_threads(1)
plan=read(here/"plan.json")
for i,cfg in enumerate(plan["parameters"]):
    opt=choose([torch.nn.Parameter(torch.ones(3,2))],lr=.1,**cfg)
    assert type(opt) is (RowDual if i%2 else AdaptiveMetric)
assert plan["pairs"][-2:]==[[6561,495102],[6562,495101]]
assert all(plan["jobs"][i]==plan["jobs"][i+1] for i in range(0,8,2))
print("8 optimizer dispatches in 4 matched pairs")
