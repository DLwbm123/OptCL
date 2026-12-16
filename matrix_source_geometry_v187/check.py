"""Verify graph partition, buffer sharing, and per-block descent on synthetic images."""
import copy
import json
import sys
import torch
from torch.nn import functional as F
from sources import Second, two, Operator
from shared import original, Metric


def check():
    sys.path.insert(0,str(original/"source"/"task_il_cifar100"))
    from models import get_resnet18_CIFAR100
    torch.manual_seed(722)
    a = get_resnet18_CIFAR100()
    b = copy.deepcopy(a)
    second = Second(b)
    x,y = torch.randn(8,3,32,32),torch.arange(8)
    rx,ry = torch.randn(4,3,32,32), torch.arange(4)+25
    target = torch.randn(4,100)
    def example(model, other):
        torch.manual_seed(145)
        main, aux = model(x),other(rx)
        loss = F.cross_entropy(main,y)+(.1*F.mse_loss(aux,target/2)+.5*F.cross_entropy(aux,ry))
        loss.backward()
        return loss.item()
    assert example(a,a)==example(b,second)
    assert all(torch.equal(v,w) for v,w in zip(a.buffers(),b.buffers(),strict=True))
    err = max(float((p.grad-q.grad-second.lookup[q].grad).norm()/p.grad.norm().clamp_min(1e-12))
              for p,q in zip(a.parameters(),b.parameters(),strict=True))
    assert err<=1e-5
    plan = dict(rate=.1,target=.0002)
    records = []
    for rule in ("guard","balance"):
        op = Operator(b,1,plan,rule,second)
        op.step(.1)
        assert op.finish()["mean"]["gradient_work"]>0
        records.append(op.audit.tolist())
    metric = Metric("cpu",torch.float32)
    for shape in [(5,15),(32,32)]:
        x = torch.randn(8,*shape)
        y = -.5*x+.2*torch.randn_like(x)
        y[0].zero_()
        y[1] = -x[1]
        y[2] = -2*x[2]
        x[3].zero_()
        for rule in ("guard","balance"):
            z,stats = two(x,y,metric,rule)
            assert torch.isfinite(z).all() and torch.isfinite(stats).all()
            assert ((x*z).sum((1,2))>=-1.e-4).all() and ((y*z).sum((1,2))>=-1.e-4).all()
            assert z.norm(dim=(1,2)).amax()<=1.00001
    return dict(max_relative_error=err,items=len(second.lookup),cases=records)


if __name__=="__main__":
    print(json.dumps(check(),indent=2,allow_nan=False))
