"""Compare channel implementations against dense product matrices."""
import json
import sys
from pathlib import Path
import torch
from channels import coordinates, proposal, observe, adapter, Operator
from geometry import Metric, inner
from exposure import fit, transform


def check():
    torch.manual_seed(13487)
    metric = Metric("cpu", torch.float32)
    records = []
    for m, c, k in [(64,3,9),(8,16,9),(7,11,1),(24,8,1)]:
        x = torch.randn(80, c*k)
        z = coordinates(x,c)
        f, audit = fit(z.T@z, None, .03)
        b = torch.kron(f,torch.eye(k))
        full = float((x@b).square().sum()/x.square().sum())
        assert abs(full-audit["after"]) < 2e-6
        g = torch.randn(3,m,c*k)
        g[2].zero_()
        u = transform(g, b.expand(3,-1,-1), metric)
        q = proposal(g, f.expand(3,-1,-1), metric, False)
        v = proposal(g, f.expand(3,-1,-1), metric, True)
        assert (inner(g,v)[:2] > 0).all() and (inner(g,q)[:2] > 0).all()
        assert (v[:2].norm(dim=(1,2))-1).abs().max() < 2e-6
        assert not q[2].count_nonzero() and not v[2].count_nonzero()
        err = float((u-q).norm()/u.norm())
        assert err < 5e-5
        records.append(dict(out=m, channels=c, positions=k, response=full, relative_error=err))
    return records


def interface():
    src = Path(__file__).resolve().parent.parent/"visual_benchmark_v170"/"source"/"task_il_cifar100"
    sys.path.insert(0,str(src))
    from models import get_resnet18_CIFAR100
    model = get_resnet18_CIFAR100()
    ps = adapter.shared(model, False)
    plan = dict(examples=64, patches=8, radius=.03, target=.0002, rate=.1)
    view = torch.utils.data.TensorDataset(torch.randn(64,3,32,32), torch.arange(64))
    before = {k:v.clone() for k, v in model.state_dict().items()}
    rng = torch.random.get_rng_state()
    factors, log = observe(model, ps, view, 143, plan, None)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert all(torch.equal(before[k],v) for k,v in model.state_dict().items()) and model.training
    n = sum(x.nbytes for x in factors)
    dense = sum(4*p[0].numel()**2 for p in ps)
    assert n == 6979620 and dense == 370051940 and len(log) == 22
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    info = []
    for fixed in (False, True):
        op = Operator(model, 1, plan, dict(zip(ps, factors, strict=True)), fixed)
        op.step(.1)
        assert op.total[5] > 0 and 0 < op.scale[0] < 1.00001
        info.append(float(op.scale[0]))
    return dict(shapes=[[u["d"], u["width"]] for u in log], channel_bytes=n,
                dense_bytes=dense, length=info)


if __name__ == "__main__":
    print(json.dumps(dict(cases=check(), interface=interface()), indent=2, allow_nan=False))
