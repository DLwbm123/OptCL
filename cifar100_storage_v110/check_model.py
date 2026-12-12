"""Exercise an actual in-place transition and reversal on random ResNet-18 weights."""
from time import perf_counter
import torch
from torchvision.models import resnet18
import run
from response_optimizer.undo import same


def main():
    torch.set_num_threads(1)
    torch.manual_seed(96734)
    torch.use_deterministic_algorithms(True)
    run.now=perf_counter
    model=resnet18(weights=None,num_classes=20).eval()
    ctrl=object.__new__(run.Compressed)
    ctrl.model=model
    ctrl.mode="selected"
    layers=run.backbone(model)
    ctrl.accepted=[p.detach().clone() for p in layers]
    ctrl.accepted_head=[p[-10:].detach().clone() for p in model.fc.parameters()]
    ctrl.anchor=[(p,p.detach()+.0001*torch.randn_like(p),i%3) for i,p in enumerate(layers)]
    ctrl.q=[p.detach()+.0001*torch.randn_like(p) for p in layers]
    ctrl.a=[.2,.25,.31]
    ctrl.log={}
    ctrl.target=torch.randn(140,10)
    saved=run.flatten(model.parameters()).detach().clone()
    f=torch.randn(140,512)
    ctrl.activate(.43,f,lambda:f)
    assert not same(run.flatten(model.parameters()),saved).all()
    assert set(vars(ctrl))=={"accepted","accepted_head","model","receipt","versions"}
    assert run.numerical_bytes(ctrl,model)==2028804
    with torch.no_grad():
        assert torch.isfinite(model(torch.randn(2,3,96,96))).all()
    ctrl.settle()
    assert same(run.flatten(model.parameters()),saved).all()
    print(ctrl.receipt)


if __name__=="__main__":
    main()
