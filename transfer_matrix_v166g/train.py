"""Held-out class orders, paired independent references and a schedule-only control."""
import copy
import gc
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"transfer_matrix_v166f"))
from runner import base, cfg, study, setup, first_task, competition, MatrixStep, external
from allocation import Allocation, Inputs
from rule import Rule


def run_one(order, seed, inputs, ref):
    seq = base.Sequence(inputs,order)
    seq.fit[1] = base.ids2(seq)
    print("pair",order,seed,flush=True)
    arms, starts, moments, mapping = {}, {}, {}, {}
    for k, origin in enumerate(cfg["origins"]):
        key = str(k)
        net = base.initialize(seed)
        low = study.low
        try:
            if origin["redistribute"]:
                study.low = Inputs(study.high,len(base.group_weights(net))+1,seed,cfg)
            first, memory, stat = first_task(net,seq,seed,inputs)
            if origin["redistribute"]:
                t0 = base.now()
                basis, first["law"] = study.low.finish()
                stat["input_seconds"] = base.now()-t0
                stat["total_seconds"] += stat["input_seconds"]
                stat["input_bytes"] = sum(v.numel()*v.element_size() for v in basis)
                stat["bytes"] += stat["input_bytes"]
            else:
                basis, first["law"] = None, {}
        finally:
            study.low = low
            base.poly = study.high
        starts[key], moments[key] = first, stat
        start = copy.deepcopy(net.state_dict())
        means = None
        for name,rule_name in origin["continuations"].items():
            net.load_state_dict(start)
            net.zero_grad(set_to_none=True)
            torch.manual_seed(seed+1)
            if rule_name in ("static","joint"):
                rule = Rule(rule_name,cfg)
            else:
                rule = Allocation(rule_name,cfg,basis,means)
            opt = MatrixStep(net,seed,memory,rule)
            if name == "static":
                assert not opt.use_turn and isinstance(rule,Rule)
            r = base.run_phase(net,seq,1,opt,seed,f"block{len(arms)}",inputs)
            r["diagnostics"] = opt.telemetry()
            r["competition"] = competition(net,seq,r["score"])
            if isinstance(rule,Allocation):
                r["allocation"] = rule.summary()
                if name == "adaptive":
                    means = rule.mean_t()
                elif name == "matched":
                    assert max(abs(a["t"]-b["t"]) for a,b in zip(
                        r["allocation"],arms["adaptive"]["allocation"])) < 1e-6
            mapping[name] = key
            arms[name] = r
            del opt,rule
        del net, memory, start, basis, means
    assert list(arms) == cfg["arms"]
    others = {n:external(seq,seed,inputs,ref,n) for n in cfg["external"]}
    return dict(order=order,seed=seed,split=seq.split,classes=seq.classes[:2].tolist(),
                starts=starts,moments=moments,origin=mapping,arms=arms,external=others)


if __name__ == "__main__":
    setup()
    inputs = base.Images("train")
    ref = base.load(deterministic=True)
    for order,seed in cfg["pairs"]:
        file = f"pair-{order}.json"
        if not (Path("results")/file).exists():
            base.write(file,run_one(order,seed,inputs,ref))
            gc.collect()
            print("complete",order,flush=True)
    print("done",flush=True)
