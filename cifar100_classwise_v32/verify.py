"""Compare the closed form with an independent null-space solve on CPU."""
import json
from pathlib import Path

import torch
from torch.nn import functional as F


def verify_solver():
    identity = torch.eye(10, dtype=torch.float64)
    maxima = torch.zeros(4, dtype=torch.float64)
    for case in range(100):
        rotation = torch.linalg.qr(torch.randn(27, 27, dtype=torch.float64)).Q
        a = rotation[:, :10]
        b = torch.randn(27, 10, dtype=torch.float64)
        if case % 4 == 0:
            b[:, 6:] = 0
        elif case % 4 == 1:
            b[:, 0] = b[:, 1]
        elif case % 4 == 2:
            b = a.clone()
        else:
            b = rotation[:, 10:20]
        b = F.normalize(b, dim=0)
        d = torch.randn(6, 27, dtype=torch.float64)
        r = a - b @ torch.linalg.solve(b.T @ b + 1e-7 * identity, b.T @ a)
        correction = -d @ a @ torch.linalg.solve(r.T @ r + .25 * identity, r.T)
        # Independently parameterize C=Z N^T, where B^T N=0.
        u, s, _ = torch.linalg.svd(b, full_matrices=True)
        null = u[:, int((s > 1e-10).sum()):]
        h = torch.eye(27, dtype=torch.float64) + 4 * a @ a.T
        reference = -4 * d @ a @ a.T @ null @ torch.linalg.solve(null.T @ h @ null, null.T)
        errors = torch.stack(((correction - reference).norm() / d.norm(),
                              (correction @ b).norm() / d.norm(),
                              ((d + correction) @ a).norm() / (d @ a).norm(),
                              correction.norm() / d.norm()))
        assert torch.isfinite(errors).all() and errors[:2].max() < 1e-4 and errors[2:].max() < 1.000001
        maxima = torch.maximum(maxima, errors)
    return dict(zip(("relative_error", "constraint_residual", "old_ratio", "correction_ratio"), maxima.tolist()))


def verify_patches():
    errors = []
    for kernel, padding, stride in [(7, 3, 2), (3, 1, 1), (3, 1, 2), (1, 0, 2)]:
        x = torch.randn(20, 3, 19, 19, dtype=torch.float64)
        labels = torch.arange(20) % 7
        membership = F.one_hot(labels, 10).double().T
        sums = (membership @ x.flatten(1)).reshape(10, *x.shape[1:])
        actual = F.unfold(sums, kernel, padding=padding, stride=stride).mean(2)
        full = F.unfold(x, kernel, padding=padding, stride=stride).mean(2)
        expected = membership @ full
        errors.append(float((actual - expected).abs().max()))
    assert max(errors) < 1e-10
    return max(errors)


if __name__ == "__main__":
    torch.manual_seed(316800)
    torch.set_num_threads(1)
    result = dict(solver=verify_solver(), patch_max_error=verify_patches())
    output = Path(__file__).parent / "results" / "verification.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result)
