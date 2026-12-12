"""Compare the low-dimensional implementation with the original primal expression."""
import torch
from operator_step import correction


def verify():
    torch.set_num_threads(1)
    torch.manual_seed(318020)
    worst = torch.zeros(2, dtype=torch.float64)
    for n in (10, 30, 64):
        for i in range(15):
            a = torch.linalg.qr(torch.randn(64, n, dtype=torch.float64)).Q
            e = torch.randn(12, n, dtype=torch.float64)
            b = torch.nn.functional.normalize(torch.randn(64, 10, dtype=torch.float64), dim=0)
            if i % 3 == 1:
                b[:, 4:] = 0.
            if i % 3 == 2:
                b = a[:, :10]
            r = a - b @ torch.linalg.pinv(b) @ a
            ref = -e @ torch.linalg.solve(r.T @ r + .25*torch.eye(n), r.T)
            v = correction(a.float(), b.float(), e.float()).double()
            err = torch.stack(((v-ref).norm(), (v@b).norm())) / e.norm()
            worst = torch.maximum(worst, err)
    assert worst.max() < 1e-5
    print("45 cases, worst primal error and normalized constraint residual", worst.tolist())


if __name__ == "__main__":
    verify()
