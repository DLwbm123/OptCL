"""Check the matrix certificate, causal use and layout on synthetic inputs."""
import json
import torch
from torch import nn
from trial import Operator, shared
from exposure import fit, observe, transform
from geometry import Metric


def check():
    torch.manual_seed(1412)
    result = []
    metric = Metric("cpu", torch.float32)
    for m, d in [(48, 12), (64, 64), (24, 128)]:
        covariances = []
        b = None
        worst = 0.
        kkt = 0.
        past_risks = []
        for j in range(5):
            u = torch.randn(d, 4+j)
            c = u@u.T
            c /= c.trace()
            old = torch.eye(d, dtype=torch.float64) if b is None else b.double()@b.double().T
            b, stats = fit(c, b, .03)
            new = b.double()@b.double().T
            inc = torch.linalg.eigvalsh(new-old).max().item()
            assert inc < 2e-6 and torch.linalg.eigvalsh(new).min() > 0.
            residual = torch.linalg.inv(new) - torch.linalg.inv(old) - stats["price"]*c.double()
            kkt = max(kkt, (residual.norm()/torch.linalg.inv(new).norm()).item())
            covariances.append(c.double())
            past_risks = [float((v*new).sum()) for v in covariances]
            worst = max(worst, max(past_risks))
            g = torch.randn(1, m, d)
            z = transform(g, b.unsqueeze(0), metric)
            assert (z*g).sum() > 0 and z.norm() <= 1.00001
            assert max(float((z.double()@v*z.double()).sum()) for v in covariances) <= .030002
        assert worst <= .030002 and kkt < 1e-4
        result.append(dict(m=m,n=d,kkt=kkt,worst_trace=worst,last=stats["after"]))
    model = nn.Sequential(nn.Conv2d(3, 6, 3), nn.BatchNorm2d(6), nn.Flatten(), nn.Linear(6*4*4, 32))
    cfg = dict(examples=64,patches=8,radius=.03,target=.0002,rate=.1)
    ps = shared(model, False)
    view = torch.utils.data.TensorDataset(torch.randn(64,3,6,6), torch.arange(64))
    previous = torch.random.get_rng_state()
    before = {k:v.detach().clone() for k,v in model.state_dict().items()}
    b, log = observe(model, ps, view, 251, cfg, None)
    assert torch.equal(torch.random.get_rng_state(), previous)
    assert all(torch.equal(before[k],v) for k,v in model.state_dict().items()) and model.training
    op = Operator(model, 1, cfg, dict(zip(ps,b)))
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    op.step(.1)
    assert (op.total[5] > 0) and (op.scale[0] > 0) and (op.scale[0] <= 1.00001)
    assert [q["rows"] for q in log] == [512, 64]
    return dict(cases=result, boundary=log, mean_ratio=op.scale[0].item())


if __name__ == "__main__":
    print(json.dumps(check(), indent=2, allow_nan=False))
