"""Compare training updates and task swaps to the original experiment kernels on CPU."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import torch
from torch import nn

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from matrix_dual_v244.optimizer import DualMetric
from matrix_transfer_context_v265.optimizer import AdaptiveMetric
from matrix_contrast_gram_v274.optimizer import ContrastMetric
from matrix_row_dual_v276.optimizer import RowDual, constrained
from matrix_evidence.optimizer import ContinualMatrix, row_leader


class Mean(nn.Module):
    def forward(self, x):
        return x.mean(1)


def verify(backbone, shape, growing, *, adaptive=False, support=None, rows=False, turn=0.):
    folder = "matrix_transfer_context_v265" if adaptive else "matrix_dual_v244"
    cls = AdaptiveMetric if adaptive else DualMetric
    if rows:
        assert adaptive
        folder, cls = "matrix_row_dual_v276", RowDual
    if turn:
        assert adaptive and not rows
        folder, cls = "matrix_contrast_gram_v274", ContrastMetric
    params = json.loads((root / folder / "plan.json").read_text())["parameters"][0]
    a = nn.Sequential(backbone, nn.Linear(16, 9))
    b = deepcopy(a)
    op = ContinualMatrix(a.parameters(), condition=adaptive,
                         coefficient=.5 if adaptive else 0., row_bound=rows, turn_degrees=turn)
    ref = cls(b.parameters(), **params)
    certified = 0
    for task in range(3):
        if growing and task:
            a[1] = nn.Linear(16, 7 + task)
            b[1] = deepcopy(a[1])
            op = op.rebind(a.parameters())
            new = cls(b.parameters(), **params)
            for p in b[0].parameters():
                new.state[p] = ref.state[p]
            ref = new
        for i in range(38):
            x = torch.randn(*shape)
            y = torch.randint(a[1].out_features, (len(x),))
            for model, optimizer in ((a, op), (b, ref)):
                optimizer.zero_grad()
                optimizer.param_groups[0]["lr"] = .1 if i < 19 else .035
                nn.functional.cross_entropy(model(x), y).backward()
                optimizer.step()
            for p, q in zip(a.parameters(), b.parameters(), strict=True):
                torch.testing.assert_close(p, q, rtol=0, atol=0)
            if i == 9:
                fresh = ContinualMatrix(a.parameters())
                checkpoint = deepcopy(op.state_dict())
                if not rows:
                    checkpoint["param_groups"][0].pop("row_bound")
                if not turn:
                    checkpoint["param_groups"][0].pop("turn_degrees")
                if not adaptive:
                    for k in ("condition", "coefficient", "_activation", "_pressure"):
                        checkpoint["param_groups"][0].pop(k)
                fresh.load_state_dict(checkpoint)
                assert fresh.param_groups[0]["row_bound"]==rows
                assert fresh.param_groups[0]["turn_degrees"]==turn
                op = fresh
        if support is not None:
            cfg = op.param_groups[0]
            assert cfg["_activation"] == support
            if growing and task and support:
                assert cfg["_pressure"] > 0.
        footprint = op.finish_task()
        info = ref.finish_task()
        if rows:
            certified += sum(r[1] for r in info["row_stats"])
        if turn:
            certified += sum(r[info["gram_fields"].index("active")] for r in info["gram"])
        assert footprint == info["history_bytes"]
        for s in op.state.values():
            assert s.keys() <= {"previous", "score", "left", "right", "cumulative", "symmetric"}
        if adaptive:
            for p, q in zip(a.parameters(), b.parameters(), strict=True):
                if p.ndim >= 2:
                    assert op.state[p]["cumulative"] == ref.state[q]["cumulative"]
                    assert op.state[p].get("symmetric") == ref.state[q].get("symmetric")
        if task == 1 and not growing:
            assert "dual" not in info
    return certified


def check_leaders():
    accepted, rejected = 0, 0
    for dtype in (torch.float32, torch.float64):
        # Near-collinear rows make the equality multiplier converge slowly.
        narrow = torch.tensor([[5, -3], [20, 4], [20, 0], [-15, 1], [-20, -4], [-20, 4]],
                              dtype=dtype)
        narrow -= narrow.mean(0, keepdim=True)
        ans, accept, bound = row_leader(narrow)
        ref, diag = constrained(narrow, .5, 26, .005)
        assert not accept and not diag[1] and bound > .005
        assert torch.equal(ans, narrow) and torch.equal(ans, ref)
        rejected += 1
        for n in (3, 17, 192, 512):
            z = torch.randn(10, n, dtype=dtype)
            uneven = z.clone()
            uneven[0].mul_(100.)
            for x in (z, uneven, z*0):
                x = x - x.mean(0, keepdim=True)
                ans, accept, bound = row_leader(x)
                ref, diag = constrained(x, .5, 26, .005)
                assert torch.equal(ans, ref) and accept == diag[1]
                if accept:
                    assert bound <= .005
                    accepted += 1
                elif x.norm() > 0.:
                    assert torch.equal(ans, x)
                    rejected += 1
    assert accepted and rejected
    print("Row references", accepted, "accepted,", rejected, "nonzero fallbacks and 8 zeros.")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(7654)
    mlp = nn.Sequential(nn.Linear(24, 32), nn.Tanh(), nn.Linear(32, 16))
    with torch.no_grad():
        mlp[0].weight.copy_(torch.randn(32, 2) @ torch.randn(2, 24))
    verify(mlp, (8, 24), True)
    verify(nn.Sequential(nn.Conv2d(3, 16, 3), nn.BatchNorm2d(16), nn.ReLU(),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten()), (8, 3, 7, 7), False)
    verify(nn.Sequential(nn.TransformerEncoderLayer(16, 2, 32, dropout=0., batch_first=True),
                         Mean()), (8, 5, 16), True)
    body = nn.Sequential(nn.Linear(28, 24), nn.GELU(), nn.Linear(24, 16))
    with torch.no_grad():
        for p in body.parameters():
            if p.ndim == 2:
                p.copy_(torch.randn(p.size(0), 2) @ torch.randn(2, p.size(1)) * .05)
    verify(body, (8, 28), True, adaptive=True, support=1.)
    verify(nn.Sequential(nn.Conv2d(3, 16, 3), nn.BatchNorm2d(16), nn.ReLU(),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten()), (8, 3, 7, 7), False,
           adaptive=True, support=0.)
    verify(nn.Sequential(nn.TransformerEncoderLayer(16, 2, 32, dropout=0., batch_first=True),
                         Mean()), (8, 5, 16), True, adaptive=True)
    print("Exact v244 and v265 CPU parity over 684 steps with 18 restores and 18 boundaries.")
    check_leaders()
    certified = verify(body, (8, 28), True, adaptive=True, support=1., rows=True)
    assert certified > 0
    verify(nn.Sequential(nn.Conv2d(3, 16, 3), nn.BatchNorm2d(16), nn.ReLU(),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten()), (8, 3, 7, 7), False,
           adaptive=True, support=0., rows=True)
    verify(nn.Sequential(nn.TransformerEncoderLayer(16, 2, 32, dropout=0., batch_first=True),
                         Mean()), (8, 5, 16), True, adaptive=True, rows=True)
    print("Exact v276 CPU parity over 342 steps with 9 restores and 9 boundaries.")
    active = verify(nn.Sequential(nn.Linear(24, 32), nn.GELU(), nn.Linear(32, 16)),
                    (8, 24), False, adaptive=True, turn=30.)
    active += verify(nn.Sequential(nn.Conv2d(3, 16, 3), nn.BatchNorm2d(16), nn.ReLU(),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten()), (8, 3, 7, 7), False,
                     adaptive=True, turn=30.)
    active += verify(nn.Sequential(nn.TransformerEncoderLayer(16, 2, 32, dropout=0., batch_first=True),
                         Mean()), (8, 5, 16), False, adaptive=True, turn=30.)
    assert active > 0
    verify(body, (8, 28), True, adaptive=True, support=1., turn=30.)
    print("Exact v274 CPU parity over 456 steps with 12 restores and", int(active),
          "fixed-model rotations.")
