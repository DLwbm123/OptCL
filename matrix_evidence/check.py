"""Compare real training updates and task swaps to the logged v244 kernel on CPU."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import torch
from torch import nn

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from matrix_dual_v244.optimizer import DualMetric
from matrix_evidence.optimizer import ContinualMatrix


class Mean(nn.Module):
    def forward(self, x):
        return x.mean(1)


def verify(backbone, shape, growing):
    params = json.loads((root / "matrix_dual_v244" / "plan.json").read_text())["parameters"][0]
    a = nn.Sequential(backbone, nn.Linear(16, 9))
    b = deepcopy(a)
    op = ContinualMatrix(a.parameters())
    ref = DualMetric(b.parameters(), **params)
    for task in range(3):
        if growing and task:
            a[1] = nn.Linear(16, 7 + task)
            b[1] = deepcopy(a[1])
            op = op.rebind(a.parameters())
            new = DualMetric(b.parameters(), **params)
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
                fresh.load_state_dict(deepcopy(op.state_dict()))
                op = fresh
        footprint = op.finish_task()
        info = ref.finish_task()
        assert footprint == info["history_bytes"]
        for s in op.state.values():
            assert s.keys() <= {"previous", "score", "left", "right"}
        if task == 1 and not growing:
            assert "dual" not in info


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
    print("Exact v244 CPU parity over 342 steps with 9 restores and 9 boundaries.")
