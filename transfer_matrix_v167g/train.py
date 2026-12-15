"""Train paired methods on untouched orders. Resolve the optimizer at each new branch."""
import gc
from functools import partial
import json
from pathlib import Path
import sys
import torch

root = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root/"transfer_matrix_v167b"))
sys.path.insert(0,str(root/"transfer_matrix_v167c"))
from plane import Plane,Step as PlaneStep
from signed import Signed,measured_first
from run import base,setup,cfg,first,continuation,Action,ConstrainedStep
from references import references

if cfg.get("use_agreement"):
    sys.path.insert(0,str(root/"transfer_matrix_v167d"))
    from agreement import Agreement, measured
if cfg.get("use_split"):
    sys.path.insert(0,str(root/"transfer_matrix_v167f"))
    from split_rule import Split
if cfg.get("use_path"):
    sys.path.insert(0,str(root/"transfer_matrix_v167e"))
    from pathway import PathRule


def pair(order,seed,inputs,ref):
    print("pair",order,seed,flush=True)
    seq = base.Sequence(inputs,order)
    seq.fit[1] = base.ids2(seq)
    assert seq.split=="development" and [len(i) for i in seq.fit[:2]]==cfg["fit"]
    assert [len(i) for i in seq.valid[:2]]==cfg["valid"]
    net = base.initialize(seed)
    if cfg.get("use_agreement"):
        t1,memory,stat,basis,old = measured(net,seq,seed,inputs)
    elif cfg["trace"]:
        t1,memory,stat,basis,old = measured_first(net,seq,seed,inputs)
    else:
        t1,memory,stat,basis = first(net,seq,seed,inputs)
    start = {k:v.clone() for k,v in net.state_dict().items()}
    arms = {}
    for index,arm in enumerate(cfg["arms"]):
        net.load_state_dict(start)
        if arm in ("retain","adaptive","shared"):
            factory,step = Action,ConstrainedStep
        elif arm in ("consensus","neutral","no_debt","average") and cfg.get("use_agreement"):
            factory,step = partial(Agreement,old=old),ConstrainedStep
        elif arm in ("split","split_zero","unsplit","no_current","fresh_only"):
            factory,step = partial(Split,old=old),PlaneStep
        elif arm in ("path","energy16","scrambled"):
            factory,step = PathRule,PlaneStep
        elif arm in ("directed","no_debt","same"):
            factory,step = partial(Signed,old=old),ConstrainedStep
        elif arm in ("oblique","delay","random_current"):
            factory,step = Plane,PlaneStep
        else:
            raise ValueError(arm)
        arms[arm] = continuation(net,seq,seed,inputs,memory,basis,arm,index,factory,step)
    del start,net,memory,basis
    doc = dict(order=order,seed=seed,split=seq.split,classes=seq.classes[:2].tolist(),
               fit=cfg["fit"],valid=cfg["valid"],starts={"0":t1},moments={"0":stat},
               origin={arm:"0" for arm in arms},arms=arms)
    doc["external"] = references(order,seed,inputs,ref,doc)
    return doc


if __name__=="__main__":
    setup()
    assert cfg["frozen"] and cfg["reference"]=="fogo" and cfg["fresh_pairs"]
    assert json.loads(Path("results/check.json").read_text())["gate"]=="pass"
    inputs = base.Images("train")
    ref = base.load(deterministic=True)
    for order,seed in cfg["pairs"]:
        filename = f"pair-{order}.json"
        if not (Path("results")/filename).exists():
            base.write(filename,pair(order,seed,inputs,ref))
            gc.collect()
            print("complete",order,flush=True)
    print("done",flush=True)
