"""Small synthetic CUDA checks. No datasets, downloaded weights or training runs."""
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from matrix_path_response_v359.optimizer import compress, modes, project, update


def tensor(values):
    return torch.tensor(values, dtype=torch.float32, device="cuda")


def close(x, ref, tol=5.e-5):
    torch.testing.assert_close(x.double(), ref.double(), rtol=tol, atol=tol)
    return float((x.double() - ref.double()).abs().max())


def dense(z, r, strength):
    mat = torch.eye(len(r), dtype=r.dtype, device=r.device) + strength.double() * r
    return torch.linalg.solve(mat, z.double().T).T


def filters():
    # Both Gram layouts, a no-truncation case, and a null input.
    a = tensor([[2, 1, 0, -1, 3], [1, 2, 0, 1, 0], [1, 0, 2, 1, 1]])
    gram_err = trace_err = filter_err = 0.
    for rows, k in ((a, 2), (a.T.contiguous(), 2), (a, 3),
                    (a.T.contiguous(), 5), (torch.zeros_like(a), 2)):
        b, tail = compress(rows, k)
        n = rows.shape[1]
        assert b.ndim == 2 and b.shape[1] == n and b.shape[0] <= k
        assert tail.ndim == 0 and tail.is_cuda and tail >= 0
        _, singular, vh = torch.linalg.svd(rows.double(), full_matrices=False)
        s2 = singular.square()
        cut = s2[k] if len(s2) > k else 0.
        expected = vh.T @ ((s2 - cut).clamp_min(0)[:, None] * vh)
        h = b.double().T @ b.double()
        gram_err = max(gram_err, close(h, expected))
        trace_err = max(trace_err, close(h.trace() + n * tail.double(),
                                         rows.double().square().sum()))
        scale = tensor(0.375)
        r = scale.double() * (h + tail.double() * torch.eye(n, device="cuda",
                                                           dtype=torch.float64))
        mode = modes(b, tail, scale)
        z = a[:2, :n].contiguous()
        for lam in (0., .1, 30.):
            strength = tensor(lam)
            result = update(z.clone(), mode, strength)
            filter_err = max(filter_err, close(result, dense(z, r, strength)))
    return dict(gram_error=gram_err, trace_error=trace_err, filter_error=filter_err)


def paths():
    b, tail, scale = tensor([[1., 0., 0.], [0., .5, 0.]]), tensor(.05), tensor(.7)
    mode = modes(b, tail, scale)
    r = scale.double() * (b.double().T @ b.double() + tail.double() *
                          torch.eye(3, device="cuda", dtype=torch.float64))
    u = tensor([[3., 4., 0.], [0., 0., 0.]]) / 5.
    v = tensor([[0., 0., 0.], [0., 0., 1.]])
    strength, length = tensor(30.), tensor(0.)
    path, step = torch.zeros_like(u), torch.zeros_like(u)
    prefix_err = 0.
    for h in (0., .5, .125, 2., 0., .75):
        p = h * u
        length = length + p.norm()
        a = strength * p.norm() / length.clamp_min(1.e-20)
        path = update(path + p, mode, a)
        step = step + update(p, mode, strength)
        exact = dense(length.double() * u.double(), r, strength)
        prefix_err = max(prefix_err, close(path, exact), close(step, exact))
    # A new force in a different row changes the time-weighted response.
    a = strength * v.norm() / (length + v.norm())
    y = update(path + v, mode, a)
    close(y, dense(path + v, r, a))
    gap = float((y - step - update(v, mode, strength)).norm())
    assert gap > 1.e-3
    return dict(prefix_error=prefix_err, changed_path_gap=gap)


def projections():
    # In these coordinates the half-space is x[0] <= -1, and the ball
    # has radius sqrt(5). Its section at x[0] = -1 has radius 2.
    p = tensor([[-1., 2.], [0., 0.]])
    g = tensor([[3., 0.], [0., 0.]])
    zero = torch.zeros_like(g)
    pairs = [(p, p), (2 * p, p), (zero, -g / 3),
             (tensor([[1., 3.], [4., 0.]]), tensor([[-1., 1.2], [1.6, 0.]])),
             (tensor([[-4., 0.], [0., 0.]]), -p.norm() * g / 3),
             (tensor([[-1.5, .1], [.5, .3]]), tensor([[-1.5, .1], [.5, .3]]))]
    all_xy = []
    err = 0.
    for y, expected in pairs:
        x, active = project(y.clone(), p, g)
        err = max(err, close(x, expected))
        assert x.norm() <= p.norm() + 2.e-5
        assert ((x - p) * g).sum() <= 2.e-5
        if ((y - p) * g).sum() > 0:
            assert active.ndim == 0 and active.dtype == torch.bool and bool(active)
        all_xy.append((x, y))
    for x, y in all_xy:
        for z, w in all_xy:
            # Firm nonexpansiveness also checks the sign of the correction.
            assert (x - z).square().sum() <= ((x - z) * (y - w)).sum() + 5.e-5
    for y, ref, grad, expected in ((2 * p, p, zero, p), (p / 2, p, zero, p / 2),
                                    (p, zero, g, zero), (p, zero, zero, zero),
                                    (p, -g, g, -g)):
        x, _ = project(y.clone(), ref, grad)
        err = max(err, close(x, expected))
    return dict(projection_error=err)


@torch.no_grad()
def main():
    if not __debug__ or torch.cuda.device_count() != 1:
        raise RuntimeError("Use one visible CUDA device and enable assertions.")
    torch.cuda.set_per_process_memory_fraction(.10, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    stats = {**filters(), **paths(), **projections()}
    print(json.dumps(stats, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
