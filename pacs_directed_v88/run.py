"""Use the same unfiltered in-domain proposal for both deployments."""
from pathlib import Path
import sys
from statistics import mean
import torch

root = Path.cwd().parent
sys.path[:0] = [str(root),str(root/"pacs_response_v50"),str(Path(__file__).resolve().parent)]
from pacs_shadow_v77.run import v,trajectory as domain,record,ORDERS
from cone import Directed


def trajectory(data,stage,seed,oi,mult,arm):
    assert arm in ("directed","scaled")
    return domain(data,stage,seed,oi,mult,arm,Directed(arm))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    data=v.Images()
    for arm in ("directed","scaled"):
        candidates={}
        for mult in (1.,.5,2.):
            rows=[trajectory(data,"cal",316010,i,mult,arm) for i in range(2)]
            candidates[mult]={k:mean(r[k] for r in rows) for k in ("ap","af","old","new","auc")}
        choice=min(candidates,key=lambda m:(-candidates[m]["ap"],candidates[m]["af"]))
        record(arm+"-selection.json",dict(selected=choice,calibration=candidates))
