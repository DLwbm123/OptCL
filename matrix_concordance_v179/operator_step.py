"""Spectral step in a short-side ball inferred from signed, ordered gradient pairs."""
from collections import defaultdict
import math
from pathlib import Path
import sys
import torch
from concordance import propose, record, solve, sq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "matrix_channels_v172"))
from geometry import Metric, cubic
from update import flat, batch


class Bank:
    def __init__(self, blocks, tasks):
        self.blocks = blocks
        self.tasks = tasks
        self.nbytes = sum(x.element_size()*x.numel() for item in blocks for x in item)


def blend(pair, old, weight):
    if old is None:
        return pair
    return tuple(torch.lerp(a, b, weight) for a, b in zip(pair, old, strict=True))


def trace(x):
    return x.diagonal(dim1=-2, dim2=-1).sum(-1)


class Motion:
    @torch.no_grad()
    def __init__(self, model, stage, book, rule, plan):
        assert rule == "paired" and plan["regularizer"] == "trace_unit"
        assert (book is None if not stage else book.tasks == stage)
        self.model, self.stage, self.book = model, stage, book
        self.plan, self.rate = plan, plan["rate"]
        grouped = defaultdict(list)
        self.vectors = []
        for p in model.parameters():
            if p.ndim == 1:
                self.vectors.append(p)
            else:
                grouped[tuple(flat(p).shape)].append(p)
        self.groups = list(grouped.values())
        assert sum(map(len, self.groups)) == 22
        sample = self.groups[0][0]
        self.vector_rate = -self.rate*cubic(sample.new_ones(()))*(.25 if stage else 1.)
        self.metric = Metric(sample.device, sample.dtype)
        self.graph = None
        self.calls = self.count = self.pairs = 0
        self.windows = []
        self.previous, self.buffer, self.task, self.maps = [], [], [], []
        self.valid = sample.new_zeros(())
        for i, ((m, n), ps) in enumerate(grouped.items()):
            template = sample.new_zeros(len(ps), m, m)
            self.previous.append(sample.new_zeros(len(ps), m, n))
            self.buffer.append((template, torch.zeros_like(template)))
            self.task.append((torch.zeros_like(template), torch.zeros_like(template)))
            if stage:
                b = solve(*(a.cpu() for a in book.blocks[i])).to(sample.device)
            else:
                b = torch.eye(m, device=sample.device, dtype=sample.dtype).repeat(len(ps), 1, 1)
            self.maps.append(b)
        self.metrics = sample.new_zeros(7, dtype=torch.float64)
        self.total = torch.zeros_like(self.metrics)
        self.peak = torch.zeros_like(self.metrics)

    def zero_grad(self):
        self.model.zero_grad(set_to_none=False)

    def kernel(self):
        rows = []
        for ps, b, prev, stats in zip(self.groups, self.maps, self.previous, self.buffer, strict=True):
            g = batch(ps, True)
            w = batch(ps)
            radius = self.rate/self.plan["rate"]*self.plan["target"]*math.sqrt(g.size(-2)*g.size(-1))
            d, ratio = propose(g, b, self.metric, radius)
            y = w + d
            for p, t in zip(ps, y.unbind(0), strict=True):
                flat(p).copy_(t)
            record(*stats, prev, self.valid, g)
            dx = y - w
            scores = (sq(dx), sq(g), -(dx*g).sum((-2,-1),keepdim=True), ratio, ratio.square())
            rows.append(torch.cat(scores, dim=-1).reshape(-1, 5))
        self.valid.fill_(1)
        for p in self.vectors:
            p.add_(p.grad*self.vector_rate)
        scores = torch.cat(rows).double()
        length, grad, work, scale, square = scores.sum(0).unbind()
        v = torch.stack((length.sqrt(), work/(length*grad).clamp_min(1e-48).sqrt(), work,
                         scale/22, square/22, (work < 0).double(), (scores[:, 2] < -1e-8).sum().double()))
        self.metrics.add_(v)
        self.total.add_(v)
        self.peak.copy_(torch.maximum(self.peak, v))

    @staticmethod
    def report(v):
        names = ("norm", "cos", "work", "mean_ratio", "mean_square_ratio", "uphill", "negative")
        values = dict(zip(names, v.tolist(), strict=True))
        assert all(math.isfinite(x) for x in values.values())
        return values

    def seal(self):
        n = self.count - 1
        assert n > 0
        moments = []
        for i, ((c, p), (whole_c, whole_p)) in enumerate(zip(self.buffer, self.task, strict=True)):
            whole_c.add_(c)
            whole_p.add_(p)
            moments.append(torch.stack((trace(c), trace(p)), dim=1)/n)
            if self.calls < 1420:
                older = None if self.book is None else self.book.blocks[i]
                pair = blend((c/n, p/n), older, .5)
                self.maps[i].copy_(solve(*(a.cpu() for a in pair)))
            self.previous[i].zero_()
            c.zero_()
            p.zero_()
        stats = torch.cat(moments).double()
        mass, lag = stats.mean(0).tolist()
        assert abs(lag) <= mass + 1e-5 and 0 <= mass <= 1 + 1e-5
        neg = float((stats[:, 1] < 0).double().mean())
        self.windows.append(dict(end=self.calls, count=self.count, mass=mass, lag=lag,
                                 negative_fraction=neg, **self.report(self.metrics/self.count)))
        self.valid.zero_()
        self.metrics.zero_()
        self.pairs += n
        self.count = 0

    @torch.no_grad()
    def step(self, rate):
        if self.rate != rate:
            self.graph = None
            self.vector_rate.mul_(rate/self.rate)
            self.rate = rate
        if self.calls < 5:
            self.kernel()
        else:
            if self.graph is None:
                self.addresses = [p.grad.data_ptr() for p in self.model.parameters()]
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.kernel()
            else:
                assert self.addresses == [p.grad.data_ptr() for p in self.model.parameters()]
            self.graph.replay()
        self.calls += 1
        self.count += 1
        if self.count == self.plan["window"] or self.calls == 1420:
            self.seal()

    @torch.no_grad()
    def finish(self):
        self.graph = None
        assert self.calls == 1420 and self.pairs == 1375 and len(self.windows) == 45
        bank = []
        for i, (c, p) in enumerate(self.task):
            older = None if self.book is None else self.book.blocks[i]
            bank.append(blend((c/self.pairs, p/self.pairs), older, self.stage/(1+self.stage)))
        checks = dict(steps=self.calls, pairs=self.pairs, windows=self.windows,
                      mean=self.report(self.total/self.calls), peak=self.report(self.peak),
                      lag_bytes=sum(x.element_size()*x.numel() for x in self.previous))
        assert checks["peak"]["uphill"] == 0 and checks["mean"]["work"] > 0
        return Bank(bank, self.stage+1), checks
