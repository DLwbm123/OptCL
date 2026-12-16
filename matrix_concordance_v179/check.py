"""Algebra checks independent of training and benchmark data."""
import json
import math
from pathlib import Path
import sys
import torch

from concordance import record, solve, tr, unit, propose

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "matrix_channels_v172"))
from geometry import Metric


def moments(seq):
    k, m, _ = seq[0].shape
    acc = seq.new_zeros((k, m, m))
    p = torch.zeros_like(acc)
    v = torch.zeros_like(seq[0])
    for i, t in enumerate(seq):
        record(acc, p, v, int(i > 0), t)
    return acc / (len(seq)-1), p / (len(seq)-1)


def check():
    torch.manual_seed(311)
    result = []
    for m, n, k in [(2, 5, 2), (10, 512, 1), (64, 64, 3), (512, 512, 1)]:
        base = torch.randn(k, m, n)
        seq = torch.randn(7, k, m, n) + base
        c, p = moments(seq)
        b = solve(c, p)
        eye = torch.eye(m)
        x = b - eye
        r = c + eye/m
        err = float((r @ x + x @ r - 2*p).norm() / (2*p.norm()))
        spectrum = torch.linalg.eigvalsh(b)
        q = torch.linalg.qr(torch.randn(m, m))[0]
        equiv = float((solve(q@c@q.T, q@p@q.T)-q@b@q.T).norm()/b.norm())
        assert err < 2e-4 and equiv < 2e-4
        assert spectrum.min() > 0 and spectrum.max() < 2
        const = base.repeat(8, 1, 1, 1)
        rev = const.clone()
        rev[1::2].neg_()
        cp, pp = moments(const)
        cn, pn = moments(rev)
        assert torch.equal(cp, cn) and torch.equal(pp, -pn)
        positive = solve(cp, pp)
        negative = solve(cn, pn)
        assert torch.allclose(positive+negative, 2*eye, atol=1e-5)
        metric = Metric(base.device, base.dtype)
        radius = math.sqrt(m*n)*2e-4
        d, ratio = propose(base, b, metric, radius)
        p1, r1 = propose(base, positive, metric, radius)
        p2, r2 = propose(base, negative, metric, radius)
        assert (r1 > 1).all() and (r2 < 1).all() and (r2 > 0).all()
        same, _ = propose(base, eye, metric, radius)
        ref = -radius*unit(metric(base)@base)
        assert torch.allclose(same, ref, atol=1e-7)
        assert all(((a*base).sum((-1, -2)) < 0).all() for a in [d, p1, p2])
        assert not propose(torch.zeros_like(base), b, metric, radius)[0].count_nonzero()
        result.append(dict(m=m, n=n, residual=err, equivariance=equiv,
                           alternating=float(r2.mean()), persistent=float(r1.mean())))
    return result


if __name__ == "__main__":
    print(json.dumps(check(), indent=2, allow_nan=False))
