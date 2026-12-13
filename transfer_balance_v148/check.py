"""Independent matrix and derivative checks, including rank and shape edge cases."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root/"transfer_transport_v144")]
from transport import Planes, flat
from planes import Axes, compare, redistribute
from paper_evidence.rotation.geometry import check, crossing_bound


def verify():
    check()
    cfg = json.loads(Path("lock.json").read_text())
    torch.manual_seed(987)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(3781)
    params = [torch.randn(*shape, dtype=torch.float64, device=device)
              for shape in [(97, 35), (17, 4, 3, 3), (12, 12), (9, 1), (1, 8), (12, 12)]]
    params[-1].zero_()
    geom = Planes(params, cfg["angle"])
    u = flat(params)
    errors = []
    for right in (True, False):
        axes = Axes(params, u, right)
        g, h, r = [torch.randn_like(u) for _ in range(3)]
        delta, _, _ = geom.change(u, g, h, right)
        pilot = axes.coordinates(delta, cfg["angle"])
        torch.testing.assert_close(axes.change(pilot), delta, atol=1e-12, rtol=1e-12)
        a, b = axes.tangent(h), axes.tangent(g)
        d = axes.tangent(r, pilot)
        x = pilot.clone().requires_grad_()
        reference, = torch.autograd.grad(r@axes.change(x), x)
        torch.testing.assert_close(d, reference, atol=1e-12, rtol=1e-12)
        y, z, stat = redistribute(axes, pilot, a, b, d, cfg, rng)
        assert stat["moved_blocks"] > 0 and stat["arc_derivative"] < 0
        assert not torch.equal(y, z)
        torch.testing.assert_close((y-pilot).norm(), (z-pilot).norm(), atol=1e-12, rtol=1e-12)
        for new in (y, z):
            diff = compare(pilot, new, a, b)
            errors.extend(diff[k] for k in ("distance_error", "old_error", "new_error"))
            raw = axes.change(new)
            torch.testing.assert_close(raw.norm(), pilot.norm(), atol=1e-12, rtol=1e-12)
            for m, v in zip(params, (u+raw).split(axes.sizes)):
                def sv(t):
                    return torch.linalg.svdvals(t.reshape(len(m), -1).cpu())
                errors.append(float((sv(m)-sv(v)).abs().max()))
        for q in (a, torch.zeros_like(pilot)):
            y1, y2, stats = redistribute(axes, pilot, a, b, q, cfg, rng)
            assert stats["moved_blocks"] == 0 and torch.equal(y1, pilot) and torch.equal(y2, pilot)
    m = torch.tensor([-1., 0., 1., 1., 1.], device=device)
    n = torch.tensor([1., -1., 0., -1., 2.], device=device)
    assert float(crossing_bound(m, n)) >= 2/5
    assert max(errors) < 1.e-10
    print("checks", device, "max residual", max(errors))


if __name__ == "__main__":
    verify()
