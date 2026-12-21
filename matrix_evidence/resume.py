"""Exact restart checks across tasks using generated inputs only.

This is an optimizer interface check. It does not evaluate model performance.
"""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .optimizer import ContinualMatrix
else:
    from optimizer import ContinualMatrix


class Regression(nn.Module):
    """Routed regression includes an inactive matrix in each phase."""
    def __init__(self):
        super().__init__()
        self.trunk = nn.Linear(13, 17)
        self.heads = nn.ModuleList([nn.Linear(17, 3) for _ in range(2)])

    def forward(self, x, stage):
        return self.heads[stage % 2](self.trunk(x).tanh())

    def batch(self, dtype):
        return torch.randn(8, 13, dtype=dtype), torch.randn(8, 3, dtype=dtype), F.mse_loss


class DensePrediction(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, 8, 3, stride=2, padding=1),
                                 nn.GroupNorm(2, 8), nn.GELU(), nn.ConvTranspose2d(8, 4, 2, 2))

    def forward(self, x, stage):
        return self.net(x)

    def batch(self, dtype):
        return torch.randn(3, 3, 8, 8, dtype=dtype), torch.randint(4, (3, 8, 8)), F.cross_entropy


class NextToken(nn.Module):
    """A tied dense embedding receives one total gradient from both roles."""
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(23, 12)
        self.cell = nn.GRU(12, 12, batch_first=True)

    def forward(self, x, stage):
        h, _ = self.cell(self.embed(x))
        return F.linear(h, self.embed.weight).transpose(1, 2)

    def batch(self, dtype):
        tokens = torch.randint(23, (6, 8))
        return tokens[:, :-1], tokens[:, 1:], F.cross_entropy


def bytes_used(optimizer):
    return sum(v.nbytes for s in optimizer.state.values() for v in s.values() if torch.is_tensor(v))


def reload(model, optimizer):
    copy = deepcopy(model)
    other = ContinualMatrix(copy.parameters())
    other.load_state_dict(deepcopy(optimizer.state_dict()))
    return copy, other


def run(cls, dtype):
    a = cls().to(dtype=dtype)
    op = ContinualMatrix(a.parameters(), condition=True, coefficient=.5)
    b, ref = reload(a, op)
    for stage in range(3):
        for step in range(36):
            x, target, loss = a.batch(dtype)
            for model, optimizer in ((a, op), (b, ref)):
                optimizer.zero_grad(set_to_none=True)
                err = loss(model(x, stage), target)
                assert torch.isfinite(err)
                err.backward()
                optimizer.step()
            for p, q in zip(a.parameters(), b.parameters(), strict=True):
                assert torch.equal(p, q)
                if isinstance(a, Regression):
                    missed = list(a.heads[1-stage % 2].parameters())
                    if any(p is w for w in missed):
                        assert p.grad is None and "count" not in op.state[p]
            if step == 13:
                b, ref = reload(b, ref)
        size = op.finish_task()
        assert size == ref.finish_task() == bytes_used(ref)
        b, ref = reload(b, ref)
        assert size == bytes_used(ref)
        for p, q in zip(a.parameters(), b.parameters(), strict=True):
            s, other = op.state[p], ref.state[q]
            assert s.keys() == other.keys()
            assert s.keys() <= {"previous", "score", "left", "right", "cumulative"}
            for k, value in s.items():
                if torch.is_tensor(value):
                    assert other[k].dtype == value.dtype and torch.equal(value, other[k])
                else:
                    assert value == other[k]
    print(cls.__name__, dtype, "exact over 108 updates, final boundary tensor bytes", size)


if __name__ == "__main__":
    torch.manual_seed(30724)
    torch.set_num_threads(1)
    for kind in (Regression, DensePrediction, NextToken):
        for fmt in (torch.float32, torch.float64):
            run(kind, fmt)
