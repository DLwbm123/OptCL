"""Low-rank correction of the actual Adam increment in a convolutional layer."""
import torch
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def measure(model, data, group, readout, moments):
    indices = data.train[group]
    lookup = (data.y[indices, None] == data.groups[group][None, :]).float()
    counts = lookup.sum(0)
    assert (counts == 450).all()
    layers = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    totals = {}
    cursor = {m: 0 for m in layers}

    def collect(m, inputs):
        x = inputs[0]
        start = cursor[m]
        cursor[m] += len(x)
        with torch.autocast("cuda", enabled=False):
            # Spatial patch extraction is linear, so unfold only the ten class means.
            matrix = lookup[start:cursor[m]].T @ x.float().flatten(1)
            batch = matrix.view(10, *x.shape[1:])
            if m not in totals:
                totals[m] = batch
            else:
                totals[m].add_(batch)

    handles = [m.register_forward_pre_hook(collect) for m in layers]
    try:
        head = moments.measure(*readout(model, data, indices))
    finally:
        for handle in handles:
            handle.remove()
    bases = {}
    for layer in layers:
        assert cursor[layer] == len(indices) and layer.groups == 1 and layer.padding_mode == "zeros"
        images = totals.pop(layer) / counts[:, None, None, None]
        vectors = F.unfold(images, layer.kernel_size, layer.dilation, layer.padding, layer.stride).mean(2).T
        u, s, _ = torch.linalg.svd(vectors.double(), full_matrices=False)
        bases[layer] = u[:, s > s[0] * 1e-6].contiguous()
    return head, bases


class Repair:
    def __init__(self, layer, old, new, preserve):
        self.layer = layer
        self.old = old.float()
        residual = old - new @ (new.T @ old) if preserve else old
        gram = residual.T @ residual
        gram.diagonal().add_(0.25)
        self.right = torch.linalg.solve(gram, residual.T).float().contiguous()

    def snapshot(self):
        return self.layer.weight.flatten(1) @ self.old

    def apply(self, before):
        weight = self.layer.weight.flatten(1)
        delta = weight @ self.old - before
        weight.addmm_(delta, self.right, alpha=-1)

    @property
    def nbytes(self):
        return self.old.nbytes + self.right.nbytes


@torch.no_grad()
def checked_step(opt, operators, bases):
    prior = [op.layer.weight.flatten(1).clone() for op in operators]
    snapshots = [op.snapshot() for op in operators]
    opt.step()
    checks = []
    for op, before, start in zip(operators, snapshots, prior):
        weights = op.layer.weight.flatten(1)
        candidate = weights.clone()
        op.apply(before)
        delta = (candidate - start).double()
        adjusted = (weights - start).double()
        correction = adjusted - delta
        new = bases[op.layer]
        denom = delta.norm().clamp_min(1e-14)
        initial_old = (delta @ op.old.double()).norm().clamp_min(1e-14)
        checks.append({
            "rank": op.old.shape[1],
            "new_leak": float((correction @ new).norm() / denom),
            "repair_ratio": float(correction.norm() / denom),
            "old_ratio": float((adjusted @ op.old.double()).norm() / initial_old),
        })
    return checks
