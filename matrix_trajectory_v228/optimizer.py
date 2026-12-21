"""Task-aware PyTorch optimizer. The only data-dependent input is p.grad."""
from collections import defaultdict
import math
import operator
from typing import NamedTuple

import torch

from .history import Bank, observe, candidates, select
from .solver import propose

RULES = ("Full", "Free", "Match", "H0L", "H1L", "H0S", "H1S",
         "Basis", "Min", "NoTest", "NoWeight", "Once", "Path")
TOTALS = ("norm", "gradient_cos", "driver_cos", "alignment", "uphill",
          "gradient_work", "driver_work")


def _positive(value):
    n = operator.index(value)
    if n <= 0:
        raise ValueError("task length must be a positive number of optimizer calls")
    return n


def _vector_coefficient(p):
    # Same scalar cubic and arithmetic precision as the v226 vector update.
    one = p.new_ones(())
    return 3/(3 + 4 * torch.sinh(torch.asinh(1.5*(3*one).sqrt())/3).square())


def _tensors(tree, device):
    if torch.is_tensor(tree):
        return tree.detach().to(device=device, copy=True)
    if isinstance(tree, dict):
        return {k: _tensors(v, device) for k, v in tree.items()}
    if isinstance(tree, list):
        return [_tensors(v, device) for v in tree]
    return tree


def _check_grad(p):
    if p.grad is not None and p.grad.layout != torch.strided:
        raise TypeError("dense total gradients are required")


class _Prepared(NamedTuple):
    stored: torch.Tensor
    z: torch.Tensor
    q: torch.Tensor | None
    observer: dict
    metrics: dict
    total: dict
    peak: dict


class _Group:
    """Batches with equal original shapes. Stored factors use short-side rows."""
    def __init__(self, params, offset, rule, saved=None):
        self.params = params
        self.offset = offset
        self.rule = rule
        self.device = params[0].device
        m = params[0].size(0)
        n = params[0].numel() // m
        self.transpose = m > n
        self.shape = len(params), min(m,n), max(m,n)
        self.observer = {}
        self.total = {}
        self.peak = {}
        records = [[] for _ in params]
        if saved is not None:
            records = _tensors(saved["records"], "cpu")
            self.observer = _tensors(saved["observer"], self.device)
            self.total = _tensors(saved["total"], self.device)
            self.peak = _tensors(saved["peak"], self.device)
        self.bank = Bank(self.shape, self.device, records, rule == "Path")

    def state(self):
        return dict(records=self.bank.export(), observer=self.observer, total=self.total, peak=self.peak)

    def orient(self, x):
        return x.mT if self.transpose else x

    def batch(self, xs):
        return self.orient(torch.stack([x.reshape(x.size(0), -1) for x in xs]))

    def prepare(self, step, n, seeds, ratio, target):
        for p in self.params:
            _check_grad(p)
        weights = self.batch(self.params)
        grad = self.batch(p.grad if p.grad is not None else torch.zeros_like(p) for p in self.params)
        stored, g, delta, z, q, line = propose(weights, grad, self.bank, ratio, self.rule, target)
        state = observe(self.observer, g, delta, step, n, seeds, self.rule)
        total = {k: self.total[k]+v if step else v for k, v in line.items()}
        peak = {k: torch.maximum(self.peak[k], v) if step else v for k, v in line.items()}
        return _Prepared(self.orient(stored), z, q, state, line, total, peak)

    def commit(self, prepared):
        for p, value in zip(self.params, prepared.stored.unbind(), strict=True):
            if p.grad is not None:
                p.copy_(value.reshape_as(p))
        self.bank.z, self.bank.q = prepared.z, prepared.q
        self.observer, self.total, self.peak = prepared.observer, prepared.total, prepared.peak

    def finish(self, n, stage):
        rows = self.bank.export()
        additions = candidates(self.observer, self.shape, n, stage, self.rule)
        means = torch.stack(list(self.total.values()), 1).div(n).tolist()
        peaks = torch.stack(list(self.peak.values()), 1).tolist()
        reports = []
        for i, (item, stats) in enumerate(additions):
            if item is not None:
                rows[i] = select(rows[i]+[item])
            stats.update(kept=[r["born"] for r in rows[i]],
                         mean=dict(zip(self.total, means[i], strict=True)),
                         peak=dict(zip(self.peak, peaks[i], strict=True)))
            reports.append(stats)
        bank = Bank(self.shape, self.device, rows, self.rule == "Path")
        payload = sum(r["L"].nbytes+r["V"].nbytes+8*(len(r)-2) for row in rows for r in row)
        cache = bank.gram.nbytes
        if bank.k:
            cache += bank.faces.nbytes + bank.inverse.nbytes + bank.inv.nbytes
        return bank, reports, payload, cache


class MatrixOptimizer(torch.optim.Optimizer):
    """One common schedule, one task clock, and at most four records per matrix.

    Set param_groups[0]["lr"] as usual. Call finish_task() after exactly
    steps_per_task calls to step(). Its optional argument is the length of
    the next task. Only the Match control may accept external scalar lengths.
    """
    def __init__(self, params, *, steps_per_task, lr=.1, rule="Full", seed=164927):
        if rule not in RULES or not math.isfinite(lr) or lr <= 0:
            raise ValueError("invalid rule or base learning rate")
        params = list(params)
        if not params or not all(isinstance(p, torch.Tensor) for p in params):
            raise ValueError("pass a flat iterable of parameters on one device")
        if len({id(p) for p in params}) != len(params):
            raise ValueError("duplicate parameters")
        self.device = params[0].device
        grouped = defaultdict(list)
        self.vectors = []
        for p in params:
            if (p.device != self.device or p.dtype not in (torch.float32, torch.float64)
                    or not p.numel() or p.layout != torch.strided):
                raise ValueError("one device and nonempty dense FP32/FP64 master parameters required")
            if p.ndim <= 1:
                self.vectors.append(p)
            else:
                grouped[(tuple(p.shape), p.dtype)].append(p)
        if not grouped:
            raise ValueError("expected at least one matrix parameter")
        super().__init__(params, dict(lr=float(lr)))
        self.rule, self.seed, self.base = rule, operator.index(seed), float(lr)
        self.steps_per_task = _positive(steps_per_task)
        self.stage = self.calls = 0
        self._layout = [(tuple(p.shape), str(p.dtype)) for p in params]
        self.groups = []
        self.blocks = 0
        for group in grouped.values():
            self.groups.append(_Group(group, self.blocks, rule))
            self.blocks += len(group)
        self._reset_totals()

    def _reset_totals(self):
        self.total = torch.zeros(len(TOTALS), device=self.device, dtype=torch.double)
        self.peak, self.early = self.total.clone(), self.total.clone()
        self.last = {}

    def _prepare_vectors(self, lr):
        pairs = []
        for p in self.vectors:
            _check_grad(p)
            if p.grad is None:
                continue
            coeff = (-lr * _vector_coefficient(p)) * (.25 if self.stage else 1.)
            pairs.append((p, p + coeff*p.grad))
        if pairs and not bool(torch.stack([torch.isfinite(v).all() for _, v in pairs]).all()):
            raise ArithmeticError("nonfinite vector proposal")
        return pairs

    @torch.no_grad()
    def step(self, closure=None, *, lengths=None):
        if closure is not None:
            raise ValueError("compute the total gradient before calling step()")
        if len(self.param_groups) != 1:
            raise ValueError("this optimizer uses a single shared schedule")
        if self.calls >= self.steps_per_task:
            raise RuntimeError("task complete, call finish_task() before another step")
        lr = float(self.param_groups[0]["lr"])
        if lr < 0 or not math.isfinite(lr):
            raise ValueError("invalid scheduled learning rate")
        if self.rule == "Match" and self.stage:
            if not isinstance(lengths, torch.Tensor) or lengths.shape != (self.blocks,):
                raise ValueError("Match requires one physical length per matrix")
            lengths = lengths.detach().to(device=self.device, dtype=torch.double)
        elif lengths is not None:
            raise ValueError("lengths are forbidden outside Match after the first task")

        vectors = self._prepare_vectors(lr)
        proposals = []
        for group in self.groups:
            start = group.offset
            end = start + len(group.params)
            target = None if lengths is None else lengths[start:end]
            # CPU probes depend on the low 32 bits of the MT19937 seed.
            seeds = [(self.seed + 1_000_003*self.stage + i) % (2**32) for i in range(start, end)]
            try:
                proposals.append(group.prepare(self.calls, self.steps_per_task, seeds,
                                               lr/self.base, target))
            except ArithmeticError as e:
                raise ArithmeticError(
                    f"task {self.stage}, step {self.calls}, blocks [{start},{end}): {e}"
                ) from e
        # This is the only commit point. A failed late block cannot advance an
        # earlier block's observer, history, statistics, vectors or task clock.
        line = {k: torch.cat([proposal.metrics[k] for proposal in proposals])
                for k in proposals[0].metrics}
        size = line["length"].norm()
        gn = line["gradient_norm"].norm()
        work = line["gradient_work"].sum()
        cosine = work/(size*gn).clamp_min(1e-24)
        summary = torch.stack((size, cosine, cosine, (gn > 0).double(), (work < 0).double(), work, work))
        if not bool(torch.isfinite(summary).all()):
            raise ArithmeticError("invalid aggregate update")
        for group, proposed in zip(self.groups, proposals, strict=True):
            group.commit(proposed)
        for p, value in vectors:
            p.copy_(value)
        self.last = line
        self.calls += 1
        self.total += summary
        self.peak = torch.maximum(self.peak, summary)
        if self.calls == min(32, self.steps_per_task):
            self.early = self.total/self.calls

    @torch.no_grad()
    def finish_task(self, next_steps=None):
        """Return JSON-friendly diagnostics, then keep only selected history."""
        if self.calls != self.steps_per_task:
            raise RuntimeError(f"expected {self.steps_per_task} steps, saw {self.calls}")
        next_steps = self.steps_per_task if next_steps is None else _positive(next_steps)
        results = [group.finish(self.calls, self.stage) for group in self.groups]
        report = dict(steps=self.calls, blocks=self.blocks, rule=self.rule, stage=self.stage,
                      history_bytes=sum(x[2] for x in results), cache_bytes=sum(x[3] for x in results),
                      parts=[item for x in results for item in x[1]])
        for name, values in (("early", self.early), ("mean", self.total/self.calls), ("peak", self.peak)):
            report[name] = dict(zip(TOTALS, values.tolist(), strict=True))
        for group, (bank, _, _, _) in zip(self.groups, results, strict=True):
            group.bank = bank
            group.observer, group.total, group.peak = {}, {}, {}
        self.stage += 1
        self.calls, self.steps_per_task = 0, next_steps
        self._reset_totals()
        return report

    def state_dict(self):
        # Keep double precision statistics out of Optimizer's parameter-dtype
        # casting path. Only tensors and plain containers go into checkpoints.
        data = super().state_dict()
        data["trajectory"] = dict(version=1, layout=self._layout, stage=self.stage,
                                  calls=self.calls, steps=self.steps_per_task, seed=self.seed,
                                  rule=self.rule, base=self.base, total=self.total, peak=self.peak,
                                  early=self.early, groups=[group.state() for group in self.groups])
        return data

    def load_state_dict(self, state_dict):
        info = state_dict["trajectory"]
        if (info["version"] != 1 or info["layout"] != self._layout or info["rule"] != self.rule
                or len(info["groups"]) != len(self.groups) or info["base"] != self.base):
            raise ValueError("incompatible optimizer layout, rule or learning-rate scale")
        n = _positive(info["steps"])
        if not 0 <= info["calls"] <= n or info["stage"] < 0:
            raise ValueError("invalid task position")
        groups = [_Group(old.params, old.offset, self.rule, value)
                  for old, value in zip(self.groups, info["groups"], strict=True)]
        totals = [_tensors(info[k], self.device) for k in ("total", "peak", "early")]
        super().load_state_dict({k: v for k, v in state_dict.items() if k != "trajectory"})
        self.groups, self.steps_per_task = groups, n
        self.stage, self.calls, self.seed = info["stage"], info["calls"], info["seed"]
        self.total, self.peak, self.early = totals
        self.last = {}
