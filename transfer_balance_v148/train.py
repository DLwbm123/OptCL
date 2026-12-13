"""Two independent cuts of a shared ordinary path, one intervention per branch."""
import torch
from step import source, fork, write, flat, now
from scoring import readout


def run(i, cfg):
    torch.cuda.reset_peak_memory_stats()
    started = now()
    t = source["Task"](i, cfg)
    print("ready", i, round(now()-started, 1), flush=True)
    parts = (t.check[:len(t.check)//2], t.check[len(t.check)//2:])
    assert len(parts[0]) == len(parts[1]) == (120 if t.text else 150)
    assert set(parts[0].tolist()).isdisjoint(parts[1].tolist())
    cuts = [t.cut*k for k in cfg["multiples"]]
    stages = sorted(set([j+d for j in cuts for d in cfg["lags"]] + [t.steps]))
    stores, extras, actions, refs, base, diagnostic, branches = {}, {}, {}, {}, {}, {}, {}
    t.start()
    if not t.text:
        old_rows = [p[:10].detach().clone() for p in t.model.fc.parameters()]
    def verify():
        if not t.text:
            assert all(torch.equal(p[:10], q) for p, q in zip(t.model.fc.parameters(), old_rows))
        else:
            assert all(p.a.shape[0] == p.b.shape[1] == 8 for p in t.task.blocks)
            assert all(not p.requires_grad and p._version == v for p, v in t.task.frozen)
        assert all(int(t.opt.state[p]["step"]) == t.steps for p in t.ps)

    for j, (x, y) in t.batches():
        if j in cuts:
            reference, stores[j], extras[j], actions[j] = fork(t, j, x, y, parts[0])
            print("prepared", i, j, round(now()-started, 1), flush=True)
        else:
            t.advance(j, x, y)
        if j in stages:
            base[j], refs[j] = readout(t, parts)
        if j in cuts:
            diagnostic[j] = {}
            try:
                for arm, wt in extras.pop(j).items():
                    write(t.ps, wt)
                    diagnostic[j][arm] = readout(t, parts, refs[j])[0]
            finally:
                write(t.ps, reference[0])
            assert torch.equal(flat(t.ps), reference[0])
            del reference, wt
    assert j == t.steps
    verify()
    for cut in cuts:
        t.cut = cut
        branches[cut] = {}
        positions = [cut, cut+cfg["horizon"], t.steps]
        assert positions[1] in stages
        for index, arm in enumerate(cfg["arms"], 1):
            if arm == "base":
                branches[cut][arm] = [base[j] for j in positions]
                continue
            t.start(stores[cut][arm])
            seq = [readout(t, parts, refs[cut])[0]]
            for j, (x, y) in t.batches():
                if j <= cut:
                    continue
                t.advance(j, x, y)
                if j in positions:
                    seq.append(readout(t, parts, refs[j])[0])
            assert len(seq) == 3 and j == t.steps
            verify()
            branches[cut][arm] = seq
            print("stage", i, cut, index, round(now()-started, 1), flush=True)
        del stores[cut]
    return dict(split="development", i=i, kind=t.kind, order=t.order, seed=t.seed, initial=t.initial,
                steps=t.steps, cuts=cuts, actions=actions, branches=branches, diagnostic=diagnostic,
                seconds=now()-started, peak_mib=torch.cuda.max_memory_allocated()/2**20)


if __name__ == "__main__":
    source["execute"](run)
