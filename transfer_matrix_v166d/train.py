"""Two-by-two evaluation with the exact v166 and v166b operators."""
import copy
import gc
from pathlib import Path
import runpy
import sys
import torch

source = Path(__file__).resolve().parent.parent/"transfer_matrix_v166b"
sys.path.insert(0, str(source))
previous = runpy.run_path(str(source/"train.py"))
from engine import cfg, base, study, first_task, setup, competition
from modes import FirstPass
from rule import Rule


class Factor(previous["Continuation"]):
    def __init__(self, net, seed, memory, name):
        super().__init__(net,seed,memory,"null" if name=="both" else name)
        if name in ("spread","both"):
            self.rule = Rule("spread",cfg)


def run(order, seed, inputs):
    seq = base.Sequence(inputs, order)
    seq.fit[1] = base.ids2(seq)
    print("pair",order,seed,flush=True)
    rows, starts, moments = {}, {}, {}
    for k,(init,branches) in enumerate((("base",("joint","spread")),("mode",("null","both")))):
        net = base.initialize(seed)
        low = study.low
        if init == "mode":
            study.low = FirstPass(net,base.group_weights(net),low,cfg)
        try:
            first, memory, stat = first_task(net, seq, seed, inputs)
            if init == "mode":
                assert study.low.detector.count == cfg["steps"][0] and study.low.key == 0
                first_modes = study.low.detector.stats()
        finally:
            study.low = low
            base.poly = study.high
        starts[init], moments[init] = first, stat
        start = copy.deepcopy(net.state_dict())
        for j, name in enumerate(branches):
            net.load_state_dict(start)
            net.zero_grad(set_to_none=True)
            torch.manual_seed(seed+1)
            opt = Factor(net,seed,memory,name)
            v = base.run_phase(net,seq,1,opt,seed,f"block{2*k+j}",inputs)
            v["diagnostics"] = opt.telemetry()
            v["competition"] = competition(net,seq,v["score"])
            v["initial"] = init
            v["counterfactual"] = previous["diagnostic"](net,seq)
            if opt.detector is not None:
                v["modes"] = opt.detector.stats()
            rows[name] = v
            del opt
        del net, memory, start
    return dict(order=order,seed=seed,split=seq.split,classes=seq.classes[:2].tolist(),
                first=starts["base"],moment=moments["base"],alternative=starts["mode"],
                alternative_moment=moments["mode"],first_modes=first_modes,arms=rows,external={})


if __name__ == "__main__":
    setup()
    inputs = base.Images("train")
    for order,seed in cfg["pairs"]:
        file = f"pair-{order}.json"
        if not (Path("results")/file).exists():
            base.write(file,run(order,seed,inputs))
            gc.collect()
            print("complete",order,flush=True)
