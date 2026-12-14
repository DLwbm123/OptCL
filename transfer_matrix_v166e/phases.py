"""Train complete first-task trajectories for a paired study of stage symmetry."""
import copy
import gc
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/"transfer_matrix_v166"))
from engine import base, cfg, study, setup, first_task, competition, MatrixStep, external
from rule import Rule, spread
from matrix import dot, norm


class FirstLaw:
    """Apply the selected matrix law before the original write and history sketch."""
    def __init__(self, low, high, spec):
        self.kernel = {7:low, 15:high}[spec["degree"]]
        self.use = spec["redistribute"]
        self.rows = []

    def __call__(self, g, lr):
        b, h, bound = self.kernel(g,lr)
        if self.use:
            s, ok = spread(g,b,cfg["rho"])
            rel = dot(g,s-b).abs()/dot(g,b).abs().clamp_min(1e-19)
            ratio = norm(s)/norm(b).clamp_min(1e-25)
            self.rows.append(torch.cat([rel,ratio,ok.float()],-1).reshape(-1,3))
            b = s
        return b, h, bound

    def finish(self):
        if not self.use:
            assert not self.rows
            return {}
        values = torch.cat(self.rows)
        assert values.shape == (21*cfg["steps"][0],3) and torch.isfinite(values).all()
        e, r, f = values.unbind(-1)
        assert e.max() < 1e-4
        return dict(max_error=e.max().item(),norm_ratio=r.mean().item(),
                    active=f.mean().item(),count=len(e))


def paired(order, seed, inputs, ref):
    seq = base.Sequence(inputs, order)
    seq.fit[1] = base.ids2(seq)
    print("pair",order,seed,flush=True)
    native, starts, moments, mapping = {}, {}, {}, {}
    for k, origin in enumerate(cfg["origins"]):
        key = str(k)
        net = base.initialize(seed)
        low = study.low
        try:
            study.low = FirstLaw(low,study.high,origin)
            first, memory, stat = first_task(net,seq,seed,inputs)
            first["law"] = study.low.finish()
        finally:
            study.low = low
            base.poly = study.high
        starts[key] = first
        moments[key] = stat
        start = copy.deepcopy(net.state_dict())
        for name, rule_name in origin["continuations"].items():
            assert name not in mapping
            mapping[name] = key
            net.load_state_dict(start)
            net.zero_grad(set_to_none=True)
            torch.manual_seed(seed+1)
            opt = MatrixStep(net,seed,memory,Rule(rule_name,cfg))
            v = base.run_phase(net,seq,1,opt,seed,f"block{len(native)}",inputs)
            v["diagnostics"] = opt.telemetry()
            v["competition"] = competition(net,seq,v["score"])
            native[name] = v
            del opt
        del net, memory, start
    assert list(native) == cfg["arms"]
    others = {n:external(seq,seed,inputs,ref,n) for n in cfg["external"]}
    return dict(order=order,seed=seed,split=seq.split,classes=seq.classes[:2].tolist(),
                starts=starts,moments=moments,origin=mapping,arms=native,external=others)


def run():
    setup()
    inputs = base.Images("train")
    ref = base.load(deterministic=True) if cfg["external"] else None
    for order,seed in cfg["pairs"]:
        file = f"pair-{order}.json"
        if not (Path("results")/file).exists():
            base.write(file,paired(order,seed,inputs,ref))
            gc.collect()
            print("complete",order,flush=True)
    print("done",flush=True)
