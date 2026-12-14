"""Matched development runs. Parts imported from v163 and v164 are unchanged."""
import copy
import gc
import importlib.util
from pathlib import Path
import sys
import torch

root = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("paired", root/"transfer_matrix_v164"/"train.py")
study = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(root/"transfer_matrix_v164"))
spec.loader.exec_module(study)
base, cfg = study.base, study.cfg
from matrix import flat, norm, tr, dot, adjust


def setup():
    assert cfg["frozen"] and cfg["split"] == "development" and cfg["steps"] == [540, 495]
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    study.low = study.Polynomial("cuda", torch.float32)
    study.high = study.Higher("cuda", torch.float32)


def first_task(net, seq, seed, inputs):
    base.expand(net, 0, seed)
    base.poly = study.low
    opt = base.Step(net, 0, "native", seed)
    first = base.run_phase(net, seq, 0, opt, seed, "native", inputs)
    opt.zero_grad()
    net.eval()
    before = base.now()
    buffers = []
    for (_, acc), ps in zip(opt.sketch, opt.parts):
        q, r = torch.linalg.qr(acc)
        d = r.diagonal(dim1=-2, dim2=-1).abs()
        assert (d.min(-1).values > 1e-7*d.max(-1).values).all()
        buffers.append((q, None, q.new_zeros((len(ps), cfg["rank"], flat(ps[0]).shape[1])), None, None))
    del opt
    sources, stat = study.moments(net, seq, buffers, seed)
    memory = sources["turn"]
    del sources, buffers
    stat["total_seconds"] = base.now() - before
    stat["bytes"] = sum(x.numel()*x.element_size() for group in memory for x in group)
    base.expand(net, 10, seed)
    return first, memory, stat


class MatrixStep(base.Step):
    """A single operator for all writable matrices, with or without persistent state."""
    def __init__(self, net, seed, memory, rule, graph=True):
        super().__init__(net, 1, "turn", seed, memory)
        self.rule = rule
        self.graph = graph
        self.use_turn = rule.name not in cfg.get("no_turn", ["free"])
        self.capture = None

    def zero_grad(self):
        self.net.zero_grad(set_to_none=False)

    def block(self, i, g, weights, memory):
        b, h, _ = study.high(g, base.RATE)
        s, h, active = self.rule(i, g, b, h, weights, memory)
        if memory is not None and self.use_turn:
            x, stats = adjust(s, h, g, memory, "turn", cfg["nu"], cfg["eps_curv"])
        else:
            x = s
            stats = s.new_zeros((*s.shape[:-2], 1, 7))
        gb = dot(g, b)
        bn = norm(b).clamp_min(1e-25)
        observed = torch.cat([stats, active.float(), norm(s)/bn, norm(s-b)/bn,
                              dot(g, x-b).abs()/gb.abs().clamp_min(1e-19),
                              dot(g, x)/gb.clamp_max(-1e-19)], dim=-1)
        return x, observed.reshape(-1, 12)

    def kernel(self):
        record = []
        for i, ps in enumerate(self.parts):
            g = torch.stack([flat(p.grad) for p in ps])
            memory = self.history[i]
            before = torch.stack([flat(p) for p in ps])
            x, diag = self.block(i, g, before, memory)
            for p, z in zip(ps, x.unbind()):
                flat(p).add_(z)
            delta = torch.stack([flat(p) for p in ps])-before
            _, y, t, _, _ = memory
            if self.use_turn:
                t.add_(tr(y) @ delta)
            self.rule.update(i, delta, memory)
            record.append(diag)
        for p in self.vectors:
            p.add_(p.grad*self.lr1)
        fc = self.net.fc
        w = fc.weight[-10:]
        before = w.clone()
        x, diag = self.block(len(self.parts), fc.weight.grad[-10:], w, None)
        w.add_(x)
        self.rule.update(len(self.parts), w-before, None)
        record.append(diag)
        fc.bias[-10:].add_(fc.bias.grad[-10:]*self.lr1)
        return torch.cat(record, dim=0)

    @torch.no_grad()
    def step(self):
        if not self.graph or len(self.rows) < 5:
            self.rows.append(self.kernel())
            return
        if self.capture is None:
            self.addresses = [p.grad.data_ptr() for p in self.net.parameters()]
            self.capture = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.capture):
                self.slot = self.kernel()
        else:
            assert self.addresses == [p.grad.data_ptr() for p in self.net.parameters()]
        self.capture.replay()
        self.rows.append(self.slot.clone())

    def telemetry(self):
        data = torch.stack(self.rows)
        assert data.shape == (cfg["steps"][1], 21, 12) and torch.isfinite(data).all()
        out = {}
        for kind, z in [("persistent", data[:, :-1]), ("fresh", data[:, -1:])]:
            rate, prog, risk, _, _, _, _, on, factor, change, error, slope = z.unbind(-1)
            assert rate.max() <= cfg["nu"]+1e-5 and risk.max() <= 1e-8 and prog.max() < 1e-4
            if self.rule.name in cfg.get("equal_progress", ["spread","sharpen","free","fresh","shared","joint"]):
                assert error.max() < 1e-4
            out[kind] = dict(count=rate.numel(), mean_rotation=rate.mean().item(),
                             rotation_error=prog.max().item(), max_risk=risk.max().item(),
                             risk_sum=risk.sum().item(), active=on.mean().item(),
                             norm_ratio=factor.mean().item(), relative_change=change.mean().item(),
                             max_error=error.max().item(), progress_ratio=slope.mean().item())
        return out


@torch.no_grad()
def competition(net, seq, saved):
    # Endpoint audit only. No examples or logits are passed back to an optimizer.
    _, z, y = seq.evaluate(net, 1)
    expected = base.score(z, y)
    assert all(all(d[k] == s[k] for k in d) for d, s in zip(expected, saved))
    old, new = z[:, :10].amax(1), z[:, 10:].amax(1)
    score = new - old
    p, q = score[y >= 10], score[y < 10]
    d = p[:, None] - q[None, :]
    auc = ((d > 0).double()+.5*(d == 0).double()).mean()
    return dict(auroc=100*auc.item(), old_gap=q.mean().item(), new_gap=p.mean().item(),
                center=score.mean().item(), separation=(p.mean()-q.mean()).item(),
                old_ties=int((q == 0).sum()), new_ties=int((p == 0).sum()))


def external(seq, seed, inputs, ref, name):
    assert name == "muon"
    net = base.initialize(seed)
    observations = []
    for stage in (0, 1):
        base.expand(net, 10*stage, seed)
        opt = ref(net, stage, name, None)
        rec = base.run_phase(net, seq, stage, opt, seed, name, inputs)
        opt.end(cfg["steps"][stage])
        if stage:
            rec["competition"] = competition(net, seq, rec["score"])
        observations.append(rec)
        del opt
    return observations


def pair(order, seed, inputs, factory, ref):
    seq = base.Sequence(inputs, order)
    seq.fit[1] = base.ids2(seq)
    print("pair", order, seed, flush=True)
    net = base.initialize(seed)
    first, memory, stat = first_task(net, seq, seed, inputs)
    start = copy.deepcopy(net.state_dict())
    arms = {}
    base.poly = study.high
    for j, name in enumerate(cfg["arms"]):
        net.load_state_dict(start)
        net.zero_grad(set_to_none=True)
        torch.manual_seed(seed+1)
        rule = factory(name, cfg)
        opt = MatrixStep(net, seed, memory, rule)
        row = base.run_phase(net, seq, 1, opt, seed, f"block{j}", inputs)
        row["diagnostics"] = opt.telemetry()
        row["competition"] = competition(net, seq, row["score"])
        if hasattr(rule, "summary"):
            row["state"] = rule.summary()
        arms[name] = row
        del opt, rule
    del net, start, memory
    others = {n: external(seq, seed, inputs, ref, n) for n in cfg["external"]}
    return dict(order=order, seed=seed, split=seq.split, classes=seq.classes[:2].tolist(),
                first=first, moment=stat, arms=arms, external=others)


def run(factory):
    setup()
    inputs = base.Images("train")
    ref = base.load(deterministic=True) if cfg["external"] else None
    for order, seed in cfg["pairs"]:
        file = f"pair-{order}.json"
        if not (Path("results")/file).exists():
            base.write(file, pair(order, seed, inputs, factory, ref))
            gc.collect()
            print("complete", order, flush=True)
    print("done", flush=True)
