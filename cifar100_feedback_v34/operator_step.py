"""Delayed feedback in the span of historical class means."""
import torch


@torch.no_grad()
def append(store, current):
    result = {}
    for layer, u in current.items():
        w = layer.weight.flatten(1)
        if layer in store:
            a, target = store[layer]
            prev = a.double()
            z = u - prev @ (prev.T @ u)
            z = z - prev @ (prev.T @ z)
            new, s, _ = torch.linalg.svd(z, full_matrices=False)
            new = new[:, s > 1e-5].float()
            result[layer] = (torch.cat([a, new], 1), torch.cat([target, w @ new], 1))
        else:
            a = u.float().contiguous()
            result[layer] = (a, w @ a)
    return result


def correction(a, b, error, ridge=1.e-7):
    # H = I + 4 A A^T. Enforce C B = 0 with the H^{-1} metric.
    c = .8
    cross = a.T @ b
    z = b - c * (a @ cross)
    m = b.double().T @ z.double()
    m.diagonal().add_(ridge)
    q = torch.linalg.solve_ex(m, z.double().T).result.to(a.dtype)
    return -c * (error @ a.T - (error @ cross) @ q)


class Block:
    def __init__(self, model, batch, store, arm, live, period=6):
        self.base = torch.optim.Adam(model.parameters(), lr=live.base.LR)
        self.closed = arm == "feedback"
        self.period = period
        self.step_id = 0
        self.strict = live.runner.strict
        self.ops = [live.LiveBasis(m, a, batch) for m, (a, _) in store.items()]
        self.targets = [y for _, y in store.values()]
        self.hooks = [op.layer.register_forward_pre_hook(self.observe(op)) for op in self.ops]
        self.stats = []

    def observe(self, op):
        def collect(m, inputs):
            if self.step_id % self.period == 0:
                op.observe(m, inputs)
        return collect

    def zero_grad(self):
        self.base.zero_grad()

    @torch.no_grad()
    def step(self):
        with self.strict():
            if self.step_id % self.period == 0 and not self.closed:
                self.origin = [op.snapshot() for op in self.ops]
            self.base.step()
            self.step_id += 1
            if self.step_id % self.period:
                return
            sample = self.step_id in (self.period, 270, 540)
            for j, op in enumerate(self.ops):
                w = op.layer.weight.flatten(1)
                a = op.old
                b = op.current
                y = self.targets[j]
                state = w @ a
                residual = state - (y if self.closed else self.origin[j])
                delta = correction(a, b, residual)
                w.add_(delta)
                if sample:
                    self.stats.append(torch.stack([(state-y).norm(), (w @ a-y).norm(), delta.norm(),
                                                   (delta @ b).norm(), y.norm(), w.norm()]))
                op.current = None

    def finish(self):
        for h in self.hooks:
            h.remove()
        if self.stats:
            t = torch.stack(self.stats).reshape(3, len(self.ops), 6).square().sum(1).sqrt()
            assert torch.isfinite(t).all()
            return t.tolist()
        return []
