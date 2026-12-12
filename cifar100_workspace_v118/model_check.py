"""CPU integration test. Only the CUDA clock and memory counters are stubbed."""
from unittest.mock import patch
from time import perf_counter
import torch
from torchvision.models import resnet18
import run
import cifar100_storage_v110.run as original
from response_optimizer.undo import same


def example(cls,trace,gain):
    torch.manual_seed(96734)
    model=resnet18(weights=None,num_classes=20).eval()
    ctrl=object.__new__(cls)
    ctrl.trace,ctrl.tile=trace,1024
    ctrl.model=model
    layers=run.backbone(model)
    ctrl.accepted=[p.detach().clone() for p in layers]
    ctrl.accepted_head=[p[-10:].detach().clone() for p in model.fc.parameters()]
    ctrl.anchor=[(p,p.detach()+.0001*torch.randn_like(p),i%3) for i,p in enumerate(layers)]
    ctrl.q=[p.detach()+.0001*torch.randn_like(p) for p in layers]
    ctrl.a=[.2,.25,.31]
    ctrl.last=ctrl.log={}
    ctrl.target=torch.randn(140,10)
    saved=run.flatten(model.parameters()).detach().clone()
    f=torch.randn(140,512)
    ctrl.activate(gain,f,lambda:f)
    assert run.numerical_bytes([ctrl.accepted,ctrl.accepted_head],model)==(44726568 if cls is run.Full else 2028804)
    if trace:
        assert ctrl.contact["undo"]["twin"]
    with torch.no_grad():
        assert torch.isfinite(model(torch.randn(2,3,96,96))).all()
        snapshot=run.flatten(model.parameters()).clone()
    ctrl.settle()
    assert "handoff" in ctrl.contact
    assert same(run.flatten(model.parameters()),saved).all()
    return snapshot


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run.now=original.now=perf_counter
    with patch.object(torch.cuda,"reset_peak_memory_stats",lambda:None), \
         patch.object(torch.cuda,"memory_allocated",lambda:0), \
         patch.object(torch.cuda,"max_memory_allocated",lambda:0):
        dense=example(run.Dense,False,.43)
        for twin in (True,False):
            assert same(dense,example(run.Tiles,twin,.43)).all()
        assert same(example(run.Dense,False,0.),example(run.Tiles,True,0.)).all()
        example(run.Full,False,.43)
    print("three compression paths, identity deployment and long-term restoration verified")
