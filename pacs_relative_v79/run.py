"""Use the same unfiltered in-domain proposal for all three deployments."""
from pathlib import Path
import sys
from statistics import mean
import torch

root = Path.cwd().parent
sys.path[:0] = [str(root),str(Path(__file__).resolve().parent)]
from budget import Budget
from pacs_shadow_v77.run import v,trajectory as domain,record,ORDERS


def trajectory(data,stage,seed,oi,mult,arm):
    assert arm in ("relative","ray","half")
    return domain(data,stage,seed,oi,mult,arm,Budget(arm))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    data=v.Images()
    for arm in ("relative","ray","half"):
        candidates={}
        for mult in (1.,.5,2.):
            rows=[trajectory(data,"cal",316010,i,mult,arm) for i in range(2)]
            candidates[mult]={k:mean(r[k] for r in rows) for k in ("ap","af","old","new","auc")}
        choice=min(candidates,key=lambda m:(-candidates[m]["ap"],candidates[m]["af"]))
        record(arm+"-selection.json",dict(selected=choice,calibration=candidates))
