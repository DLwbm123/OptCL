"""Apply the same mobility to each kernel position without materialising a product."""
from pathlib import Path
import importlib.util
import sys
import torch

prev_root = Path(__file__).resolve().parent.parent/"matrix_exposure_v182"
sys.path.insert(0, str(prev_root))
spec = importlib.util.spec_from_file_location("exposure_adapter", prev_root/"trial.py")
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)
from exposure import fit, rows, transform
from shared import Matrix as Base
from geometry import inner


def coordinates(x, c):
    """C-order convolution patches [channel, height, width]."""
    return x.reshape(x.shape[0], c, -1).transpose(1, 2).reshape(-1, c)


def right(g, b):
    """Compute g (b tensor-product I) on a stack of equally shaped matrices."""
    t, m, n = g.shape
    c = b.size(-1)
    assert b.shape == (t, c, c) and n % c == 0
    if n == c:
        return g@b
    z = g.reshape(t, m, c, n//c).transpose(2, 3).reshape(t, -1, c)
    return (z@b).reshape(t, m, n//c, c).transpose(2, 3).reshape(t, m, n)


def proposal(g, b, metric, fixed):
    if b is None:
        return transform(g, None, metric)
    u = transform(right(g, b), None, metric)
    q = right(u, b.transpose(1, 2))
    return q/inner(q,q).sqrt().clamp_min(1e-20) if fixed else q


class Operator(adapter.Operator):
    def __init__(self, model, stage, plan, factors, fixed):
        super().__init__(model, stage, plan, factors)
        self.fixed = fixed

    def direction(self, g, factor):
        return proposal(g, factor, self.metric, self.fixed)


@torch.no_grad()
def observe(model, parameters, view, seed, plan, previous, fitter=fit):
    """Estimate the partial trace on current-task inputs after training."""
    device = parameters[0].device
    rand = torch.Generator(device=device).manual_seed(seed)
    layers = {m.weight: m for m in model.modules()
              if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))}
    states = [(m, m.training) for m in model.modules()]
    moments = [p.new_zeros((p.shape[1],p.shape[1])) for p in parameters]
    counts = [0]*len(parameters)

    def hook(i):
        def record(module, args):
            x = rows(module, args[0].detach(), plan["patches"], rand)
            counts[i] += x.shape[0]
            z = coordinates(x, moments[i].shape[0])
            moments[i].addmm_(z.T, z)
        return record

    handles = [layers[p].register_forward_pre_hook(hook(i)) for i,p in enumerate(parameters)]
    try:
        model.eval()
        g = torch.Generator().manual_seed(seed)
        ids = torch.randperm(len(view), generator=g)[:plan["examples"]].tolist()
        assert len(ids) == plan["examples"] and len(ids) % 64 == 0
        with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
            for offset in range(0,len(ids),64):
                x = torch.stack([view[j][0] for j in ids[offset:offset+64]])
                model(x.to(device))
    finally:
        for h in handles:
            h.remove()
        for m, training in states:
            m.training = training

    log, history = [], []
    for i, (c, p) in enumerate(zip(moments, parameters, strict=True)):
        assert counts[i] >= plan["examples"]
        b, audit = fitter(c, None if previous is None else previous[i], plan["radius"])
        history.append(b)
        log.append(dict(matrix=i, patches=counts[i], width=p[0].numel(), **audit))
    return history, log


class Matrix(Base):
    def __init__(self, model, task, state, stage, book):
        super().__init__(model, task, state, stage, book)
        self.params = adapter.shared(model, self.private)
        self.history = getattr(state, "past", None)
        self.plan = state.plan
        assert state.rule in ("channel","direction")
        if stage:
            factors = dict(zip(self.params, self.history, strict=True))
            self.op = Operator(self.net, stage, self.plan, factors, state.rule == "direction")
        else:
            assert self.history is None

    @torch.no_grad()
    def finish(self):
        data = super().finish()
        log = []
        if self.stage:
            length, cost, work = (self.op.scale/self.op.calls).tolist()
            assert 0 < length <= 1.00001 and cost > 0 and work > 0
            data["checks"].update(weight_ratio=length, mean_cost=cost, mean_work=work)
        if self.stage+1 < self.state.task.n_chunks:
            seed = 112487 + 13*self.state.job[3]+self.stage
            self.state.past, log = observe(self.model, self.params, self.state.task._train_datasets[self.stage],
                                           seed, self.plan, self.history)
            data["optimizer_history"] = sum(b.nbytes for b in self.state.past)
        data["exposure"] = log
        return data
