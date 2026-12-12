"""CPU model integration. No training or validation examples are scored here."""
from pathlib import Path
from types import SimpleNamespace
import os
import sys
import json
import torch
from torchvision.models import resnet18

os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",
                  TOKENIZERS_PARALLELISM="false")
sys.path.insert(0,str(Path.cwd().parent))
from run import MarginGuard, group, Language, margins
from language import last_scores


def synthetic():
    torch.manual_seed(741499)
    x=torch.randn(64,6)
    ps = [torch.nn.Parameter(torch.zeros(6,4)) for _ in range(4)]
    ends = [torch.randn_like(p) for p in ps]
    bias=torch.randn(64,4)
    def scores():
        s=[x@p for p in ps]
        return bias+s[0]+s[1]+s[0].sin()*s[2]+.2*s[3]
    for mode in MarginGuard.modes:
        for p in ps:
            p.data.zero_()
            p.grad=torch.ones_like(p)
        ctrl=MarginGuard([[p] for p in ps],mode)
        ctrl.begin()
        with torch.no_grad():
            for p,e in zip(ps,ends):
                p.copy_(e)
            z=scores()
            y=z.argmax(1)
            ref=margins(z,y)[0]
        outcome=ctrl.commit(lambda:(scores(),y), torch.tensor([0,1]))
        with torch.no_grad():
            q=scores()
            gap=margins(q,y)[0]-.5*ref
            assert (gap.mean() if mode=="average" else gap.min())>=-1.e-9
            with ctrl.equal_cost():
                for p,e in zip(ps,ends):
                    torch.testing.assert_close(p,e*ctrl.ray)
            assert torch.equal(q,scores())
        assert all((p.grad==1.).all() for p in ps)
        assert len(outcome["cuts"])>0
        ctrl.release()
        print(mode,outcome["lost"],len(outcome["cuts"]),round(outcome["relative_energy"],4))
    # Inconsistent ordering must undo all exploratory writes.
    ctl=MarginGuard([[p] for p in ps])
    ctl.begin()
    with torch.no_grad():
        for p,e in zip(ps,ends):
            p.copy_(e)
    labels=iter([y,y.roll(1)])
    try:
        ctl.commit(lambda:(scores(),next(labels)),torch.tensor([0,1]))
    except ValueError as exc:
        assert "panel changed" in str(exc)
    else:
        raise AssertionError("unexpected success")
    assert all(torch.equal(e,p) for p,e in zip(ps,ends))


def inspect(task,text,forward,old):
    blocks=group(task,text)
    ctrl=MarginGuard(blocks, budget=3)
    ctrl.begin()
    with torch.no_grad():
        for p in task.writable:
            p.add_(torch.randn_like(p)*(.006 if text else .003))
        z=forward()
        y=z.argmax(1)
        m=margins(z,y)[0]
    report=ctrl.commit(lambda:(forward(),y),old)
    with torch.no_grad():
        after=forward()
        assert (margins(after,y)[0][m>0]>=m[m>0]*.5).all()
        with ctrl.equal_cost():
            assert torch.isfinite(forward()).all()
        assert torch.equal(forward(),after)
    assert report["lost"]==0 and report["missed"]==0
    print("actual network",len(blocks),report["protected"],report["backward"],
          report["relative_energy"],report["telescoping"])
    ctrl.release()


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    synthetic()
    im=torch.randn(8,3,96,96)
    m=resnet18(weights=None,num_classes=20).eval()
    vision=SimpleNamespace(model=m,writable=[p for k,p in m.named_parameters() if not k.startswith("fc.")])
    inspect(vision,False,lambda:m(im),torch.arange(10))
    cfg=json.loads(Path("lock.json").read_text())
    text=Language(Path.cwd().parent/"resources_v104",cfg["language"],device="cpu")
    tokens=torch.randint(10,500,(8,9))
    lengths=torch.tensor([6,7,8,9]*2)
    inspect(text,True,lambda:last_scores(text.model,tokens,lengths),torch.arange(15))
    assert all(not p.requires_grad and p._version==v for p,v in text.frozen)
