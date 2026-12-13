"""Numerical reference for a single-sided rotation. No training or data access."""

import math
import torch


def turn(pairs, x):
    """pairs has shape (active planes, 2, width). Transpose before pairing for right turns."""
    scale = pairs.norm(dim=(1, 2))
    if not torch.all((scale > 0) & (x.abs() < 2 * scale)):
        raise ValueError("Leave zero planes fixed and keep chords inside the chart.")
    angle = 2 * torch.asin(x / (2 * scale))
    quarter = torch.stack((-pairs[:, 1], pairs[:, 0]), dim=1)
    return angle.cos()[:, None, None] * pairs + angle.sin()[:, None, None] * quarter


def crossing_bound(before, after):
    """Upper bound on the batch fraction going from a strict win to a non-win."""
    if before.numel() == 0 or before.shape != after.shape:
        raise ValueError("Expected nonempty paired margins.")
    keep = before > 0
    drop = (before[keep] - after[keep]).relu().square()
    return (2 * drop / (before[keep].square() + drop)).sum() / before.numel()


def redirect(x, a, b, grad, scale, phase):
    """Keep the two linear scores and the response distance. Inputs are FP64 vectors."""
    if any(t.shape != x.shape or t.dtype != torch.float64 or t.ndim != 1
           for t in (x, a, b, grad, scale)):
        raise ValueError("Expected equally sized vectors in float64.")
    if not (0 < phase < math.pi / 2 and torch.all(x.abs() < 2 * scale)):
        raise ValueError("Invalid arc or starting point.")
    # Two columns only. Drop zero or linearly dependent constraints.
    mat = torch.stack((a, b), dim=1)
    mat = mat / mat.norm(dim=0).clamp_min(torch.finfo(mat.dtype).tiny)
    q, s, _ = torch.linalg.svd(mat, full_matrices=False)
    q = q[:, s > 1e-12]
    center = q @ (q.T @ x)
    free = x - center
    radius = free.norm()
    if radius <= 1e-10 * x.norm():
        return x
    direction = free / radius
    tangent = grad - q @ (q.T @ grad)
    tangent = tangent - (tangent @ direction) * direction
    if tangent.norm() <= 1e-10 * grad.norm():
        return x
    trial = center + math.cos(phase) * free - math.sin(phase) * radius * tangent / tangent.norm()
    # Never clip individual coordinates, which would invalidate the equalities.
    return trial if torch.all(trial.abs() < 2 * scale) else x


def check():
    rng = torch.Generator().manual_seed(17)

    def sample(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.float64)

    pairs = sample(12, 2, 7)
    scale = pairs.norm(dim=(1, 2))
    pilot = (2 * math.sin(math.radians(5)) * scale * sample(12).sign()).requires_grad_()
    a, b = sample(12), sample(12)
    j = sample(10, 12)
    margin = sample(10).abs() + 0.1

    def objective(x):
        return crossing_bound(margin, margin + j @ x)

    g, = torch.autograd.grad(objective(pilot), pilot)
    x = pilot.detach()
    y = redirect(x, a, b, g, scale, 1e-4)
    assert objective(y) < objective(x)
    for u in (a, b):
        torch.testing.assert_close(y @ u, x @ u, atol=1e-12, rtol=1e-12)
    for u in (x, y):
        after = turn(pairs, u)
        torch.testing.assert_close((after - pairs).norm(), x.norm(), atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(torch.linalg.svdvals(after.flatten(0, 1)),
                                   torch.linalg.svdvals(pairs.flatten(0, 1)))
        lost = ((margin + j @ u) <= 0).double().mean()
        assert lost <= objective(u)
    assert torch.equal(redirect(x, x, b, g, scale, 0.1), x)
    assert torch.equal(redirect(x, a, b, b, scale, 0.1), x)
    print("CPU algebra checks passed. No model trained.")


if __name__ == "__main__":
    check()
