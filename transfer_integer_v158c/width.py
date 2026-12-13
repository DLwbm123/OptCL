"""Sensitivity check. Reproduce the six frozen text endpoints with a common A width."""
from pathlib import Path
import gc
import json
import os
import torch
from train import prior,refine

source=prior["source"]


def select(t,mem,ids,old,new):
    assert t.text
    task=t.task
    width=int(task.lens[ids].max())
    panel=set(ids.tolist())
    normal=task.scores
    last=normal.__func__.__globals__["last_scores"]
    def fixed(index):
        if not set(index.tolist()).issubset(panel):
            return normal(index)
        i=torch.as_tensor(index,device=task.device)
        return last(task.model,task.tokens[i,:width],task.lengths[i]),task.targets[i]
    # Installed after T2. The fit set, held panels and old development set retain their original path.
    task.scores=fixed
    choices,plan,inputs=prior["select"](t,mem,ids,old,new,polish=refine)
    plan["common_width"]=width
    return choices,plan,inputs


def run(index,cfg):
    prior_row=json.loads(Path(f"results/pair-{index:02d}.json").read_text())
    row=prior["shared"]["run"](index,cfg,select=select,audit=prior["held"])
    assert row["kind"]=="language" and row["order"]==prior_row["order"]
    baseline=row["arms"]["base"]
    for key in ("check","new","old"):
        assert baseline[key]==prior_row["arms"]["base"][key]
    assert baseline["risk"]["n"]-baseline["risk"]["cross"]==sum(row["plan"]["missed"].values())
    for arm in ("integer_exchange","integer_repair"):
        assert row["plan"]["records"][arm]["written"]["teacher"]>=row["plan"]["records"]["pool"]["written"]["teacher"]
    return row


if __name__=="__main__":
    source["setup"]()
    cfg=json.loads(Path("lock.json").read_text())
    for index in ((3,12),(6,15),(9,18))[int(os.environ["LANE"])]:
        path=Path(f"results/width-{index:02d}.json")
        if path.exists():
            assert json.loads(path.read_text())["i"]==index
            continue
        source["record"](path,run(index,cfg))
        print("complete",index,flush=True)
        gc.collect()
        torch.cuda.empty_cache()
