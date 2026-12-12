"""Calibrate joint response correction on the existing shared-head development split."""
from pathlib import Path
import sys
import torch
from statistics import mean

root = Path.cwd().parent
sys.path[:0] = [str(root),str(root/"pacs_response_v50")]
from pacs_response_v50.run import v,trajectory,record
from coupled import Coupled


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    data = v.Images()
    for anchor in ("joint","increment","separate"):
        candidates = {}
        for mult in (1.,.5,2.):
            rows = [trajectory(data,"cal",316010,i,mult,anchor,Coupled("local" if anchor=="increment" else anchor)) for i in range(2)]
            candidates[mult] = {k:mean(r[k] for r in rows) for k in ("ap","af","old","new","auc")}
        selected = min(candidates,key=lambda m:(-candidates[m]["ap"],candidates[m]["af"]))
        record(anchor+"-selection.json",dict(selected=selected,calibration=candidates))
