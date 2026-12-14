"""Two paired first-task origins and four continuations for the null mode audit."""
import copy
import gc
from pathlib import Path
import sys
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent/"transfer_matrix_v166"))
from engine import base, cfg, study, setup, first_task, competition, MatrixStep
from modes import Detector, FirstPass


class Native:
    def __init__(self, name):
        self.name = name

    def __call__(self, i, g, b, h, weights, memory):
        return b, h, b.new_zeros((*b.shape[:-2],1,1))

    def update(self, i, delta, memory):
        pass


class Continuation(MatrixStep):
    def __init__(self, net, seed, memory, name):
        super().__init__(net, seed, memory, Native(name))
        self.detector = Detector(cfg) if name in ("null","second_only") else None

    def block(self, i, g, weights, memory):
        x, stats = super().block(i, g, weights, memory)
        if self.detector is not None:
            x = self.detector.adjust(i, g, weights, x, memory)
            self.detector.observe(i, g, memory)
        return x, stats

    def step(self):
        d = self.detector
        if d is not None:
            self.graph = d.count >= cfg["window"]
        super().step()
        if d is not None:
            d.count += 1


@torch.no_grad()
def diagnostic(net, seq):
    _, z, y = seq.evaluate(net, 1)
    groups = z.reshape(len(z), 2, 10)
    offset = groups.mean(-1)
    gap = offset[:,1]-offset[:,0]
    centered = (groups-offset[:,:,None]).flatten(1)
    old, new = base.score(centered,y)
    return dict(centered_old=old["seen"],centered_new=new["seen"],
                old_offset=gap[:500].mean().item(),new_offset=gap[500:].mean().item(),
                offset_std=gap.std().item(),offset=gap.mean().item())


def paired(order, seed, inputs):
    seq = base.Sequence(inputs,order)
    seq.fit[1] = base.ids2(seq)
    print("pair",order,seed,flush=True)
    records, firsts, moments, detections = {}, {}, {}, {}
    for k,(init, branches) in enumerate((("base",("joint","second_only")),
                                         ("mode",("first_only","null")))):
        net = base.initialize(seed)
        low = study.low
        if init == "mode":
            # first_task constructs the first writable matrix before its first call.
            hook = FirstPass(net, base.group_weights(net), low, cfg)
            study.low = hook
        try:
            first, memory, stat = first_task(net,seq,seed,inputs)
        finally:
            study.low = low
            base.poly = study.high
        if init == "mode":
            assert hook.detector.count == cfg["steps"][0] and hook.key == 0
            detections[init] = hook.detector.stats()
            del hook
        firsts[init], moments[init] = first, stat
        start = copy.deepcopy(net.state_dict())
        for j, name in enumerate(branches):
            net.load_state_dict(start)
            net.zero_grad(set_to_none=True)
            torch.manual_seed(seed+1)
            opt = Continuation(net,seed,memory,name)
            v = base.run_phase(net,seq,1,opt,seed,f"stream{2*k+j}",inputs)
            v["diagnostics"] = opt.telemetry()
            v["competition"] = competition(net,seq,v["score"])
            v["initial"] = init
            v["counterfactual"] = diagnostic(net,seq)
            if opt.detector is not None:
                v["modes"] = opt.detector.stats()
            records[name] = v
            del opt
        del net, memory, start
    return dict(order=order,seed=seed,split=seq.split,classes=seq.classes[:2].tolist(),
                first=firsts["base"],moment=moments["base"],alternative=firsts["mode"],
                alternative_moment=moments["mode"],first_modes=detections["mode"],
                arms={k:records[k] for k in cfg["arms"]},external={})


if __name__ == "__main__":
    setup()
    inputs = base.Images("train")
    for order,seed in cfg["pairs"]:
        file = f"pair-{order}.json"
        if not (Path("results")/file).exists():
            base.write(file,paired(order,seed,inputs))
            gc.collect()
            print("complete",order,flush=True)
    print("done",flush=True)
