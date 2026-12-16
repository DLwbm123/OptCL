"""Audit the joint response bound and the matched step at a common state."""
import json
import torch
import trial
from exposure import transform
from geometry import Metric
from lifetime import length_only, pool, factor


def check():
    torch.manual_seed(18535)
    metric = Metric("cpu", torch.float32)
    cases = []
    for m, n in [(128, 16), (32, 32), (14, 88)]:
        h, old, lam = None, torch.eye(n, dtype=torch.double), 0.
        errors, increases, size_delta, responses = [], [], [], []
        for j in range(1, 10):
            x = torch.randn(n, 3+j)
            h, _ = pool(x@x.T, h, .03)
            b, audit = factor(h, j, .03)
            new = b.double()@b.double().T
            assert torch.linalg.eigvalsh(new).min() > 0
            price = audit["price"]/float(h.trace())
            assert price >= lam-1.e-6
            lam = price
            increases.append(float(torch.linalg.eigvalsh(new-old).max()))
            old = new
            errors.append(abs(float((new*h.double()).sum())-.03))
            g = torch.randn(3, m, n)
            g[2].zero_()
            u = transform(g, b[None], metric)
            v = length_only(g, b[None], metric)
            size_delta.append(float((u.norm(dim=(1,2))-v.norm(dim=(1,2))).abs().max()))
            for z in (u, v):
                assert torch.all((z[:2]*g[:2]).sum((1,2))>0)
                assert not torch.count_nonzero(z[2])
            responses.append(float(((u@h)*u).sum((1,2)).max()))
        assert max(increases)<2e-5 and max(errors)<3e-6
        assert max(size_delta)<2e-6 and max(responses)<.030003
        cases.append(dict(m=m, n=n, total_error=max(errors),
                          max_eigen_increase=max(increases),
                          length_error=max(size_delta), max_response=max(responses)))
    return cases


if __name__ == "__main__":
    print(json.dumps(check(), indent=2, allow_nan=False))
