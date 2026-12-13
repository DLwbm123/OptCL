"""Replay the nine v148 base trajectories. No measured gradient can change any action."""
import json
import torch
from torch.nn import functional as F

from components import ROOT, select, flat, cosine
from step import source, write, now
from scoring import observe, compare, measuring, batches

previous = ROOT/"transfer_balance_v148/results"


def gradients(t, group):
    """Evaluation only. Full and restricted losses use the same examples and point."""
    ids = (t.task.valid if t.text else t.task.seq.valid)[group]
    full, inside = ([torch.zeros_like(p) for p in t.matrices] for _ in range(2))
    with measuring(t):
        for z, y in batches(t, ids, dev=True):
            cols = (t.task.by_order[15*group:15*(group+1)].sort().values if t.text
                    else torch.arange(10*group,10*(group+1), device=y.device))
            local = (cols[None, :] == y[:,None]).long()
            assert (local.sum(1) == 1).all()
            losses = (F.cross_entropy(z,y,reduction="sum"),
                      F.cross_entropy(z[:,cols],local.argmax(1),reduction="sum"))
            for k, dest in enumerate((full, inside)):
                gs = torch.autograd.grad(losses[k]/len(ids), t.matrices, retain_graph=k==0)
                for d, g in zip(dest, gs):
                    d.add_(g)
    return flat(full), flat(inside)


@torch.no_grad()
def audit(t, refs=None):
    dev = t.task.valid if t.text else t.task.seq.valid
    obs = {k:observe(t, dev[g], g, True) for g, k in enumerate(("old", "new"))}
    if refs is None:
        refs = obs
    return {k:compare(v,refs[k]) for k,v in obs.items()}, obs


def judge(t, index, locked, prior):
    w, pairs, info = locked
    write(t.ps, w)
    ordinary, refs = audit(t)
    key = str(min(index,t.cut*2))
    offset = 0 if index < t.steps else -1
    def same(obs, ref):
        for k in ("old","new"):
            for field, value in obs[k].items():
                if field in ("won","lost","strict_lost","risk") and offset:
                    continue
                assert value == ref[k][field], (index, k, field, value, ref[k][field])
    same(ordinary, prior["branches"][key]["base"][offset])
    g = dict(zip(("old","old_inside","new","new_inside"), (*gradients(t,0), *gradients(t,1))))
    measurements = {}
    for name, pair in pairs.items():
        diff = pair[0]-pair[1]
        slopes = {key: -cosine(diff, v) for key,v in g.items()}
        vals = []
        for param in pair:
            write(t.matrices, param)
            vals.append(audit(t,refs)[0])
        if name=="step" and index < t.steps:
            same(vals[0],prior["branches"][key]["pilot"][0])
            same(vals[1],prior["diagnostic"][key]["reverse"])
        measurements[name] = dict(plus=vals[0], minus=vals[1], slopes=slopes)
    write(t.ps, w)
    return dict(index=index, info=info, base=ordinary, measurements=measurements, replayed=True)


def run(i,cfg):
    torch.cuda.reset_peak_memory_stats()
    start = now()
    t = source["Task"](i,cfg)
    print("ready", i, round(now()-start,1), flush=True)
    t.start()
    origin = flat(t.matrices)
    cuts = [t.cut*k for k in cfg["multiples"]]
    plans = {}
    for j, (x,y) in t.batches():
        if j in cuts:
            plans[j] = select(t, j, x, y, origin)
        else:
            t.advance(j, x, y)
    assert j == t.steps and list(plans) == cuts
    print("locked", i, round(now()-start,1), flush=True)
    prior = json.loads((previous/f"pair-{i:02d}.json").read_text())
    assert t.initial == prior["initial"] and t.seed==prior["seed"] and t.order==prior["order"]
    # Once proposals exist the optimizer is never invoked again.
    del t.opt
    if t.text:
        assert all(not p.requires_grad and p._version==v for p,v in t.task.frozen)
    states = []
    for j in cuts:
        states.append(judge(t, j, plans.pop(j), prior))
        print("scored", i, j, round(now()-start,1), flush=True)
    return dict(i=i, split="development", kind=t.kind, order=t.order, seed=t.seed, steps=t.steps,
                states=states, seconds=now()-start, peak_mib=torch.cuda.max_memory_allocated()/2**20)


if __name__ == "__main__":
    source["execute"](run)
