"""Shared T1 trajectory and branch-isolated T2 updates."""
import copy
import gc
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"transfer_matrix_v166"))
from engine import base, cfg, study, setup, first_task, competition, MatrixStep, external
from allocation import Allocation, Inputs, random_plane


def train_one(order, seed, inputs, ref):
    seq = base.Sequence(inputs, order)
    seq.fit[1] = base.ids2(seq)
    print("pair",order,seed,flush=True)
    net = base.initialize(seed)
    low = study.low
    try:
        study.low = Inputs(study.high,len(base.group_weights(net))+1,seed,cfg)
        first, memory, stat = first_task(net,seq,seed,inputs)
        t0 = base.now()
        basis, first["law"] = study.low.finish()
        stat["input_seconds"] = base.now()-t0
        stat["total_seconds"] += stat["input_seconds"]
        stat["input_bytes"] = sum(v.numel()*v.element_size() for v in basis)
        stat["bytes"] += stat["input_bytes"]
    finally:
        study.low = low
        base.poly = study.high
    start = copy.deepcopy(net.state_dict())
    arms, means = {}, None
    for j,name in enumerate(cfg["arms"]):
        net.load_state_dict(start)
        net.zero_grad(set_to_none=True)
        torch.manual_seed(seed+1)
        v = random_plane(basis,seed+cfg["random_seed"]) if name == "random" else basis
        rule = Allocation(name,cfg,v,means)
        opt = MatrixStep(net,seed,memory,rule)
        r = base.run_phase(net,seq,1,opt,seed,f"block{j}",inputs)
        r["diagnostics"] = opt.telemetry()
        r["competition"] = competition(net,seq,r["score"])
        r["allocation"] = rule.summary()
        if name == "adaptive":
            means = rule.mean_t()
        elif name == "matched":
            assert max(abs(a["t"]-b["t"]) for a,b in zip(r["allocation"],arms["adaptive"]["allocation"])) < 1e-6
        arms[name] = r
        del opt,rule,v
    del net, memory, start, means, basis
    others = {n:external(seq,seed,inputs,ref,n) for n in cfg["external"]}
    return dict(order=order,seed=seed,split=seq.split,classes=seq.classes[:2].tolist(),
                starts={"0":first},moments={"0":stat},origin={k:"0" for k in arms},arms=arms,external=others)


def run():
    setup()
    inputs = base.Images("train")
    ref = base.load(deterministic=True) if cfg["external"] else None
    for order,seed in cfg["pairs"]:
        file = f"pair-{order}.json"
        if not (Path("results")/file).exists():
            base.write(file,train_one(order,seed,inputs,ref))
            gc.collect()
            print("complete",order,flush=True)
    print("done",flush=True)
