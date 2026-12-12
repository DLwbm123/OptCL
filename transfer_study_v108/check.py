"""Check the real module shapes and stored bytes using only synthetic inputs, on CPU."""
from pathlib import Path
import os
import json
import torch
from torch import nn
from torchvision.models import resnet18

os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",
                  TOKENIZERS_PARALLELISM="false")
from analyze import response_size
from transfer_study_v108.run import Bilinear,Language,measure,Apply
from language import last_scores


def inspect(setting,layers,observe):
    owner=Bilinear(layers,16)
    for i in range(2):
        owner.start()
        writable=[p for l in layers for p in l.parameters() if p.requires_grad]
        opt=torch.optim.Adam(writable,lr=.0001)
        if i:
            record=Apply(owner,2)
            handle=opt.register_step_post_hook(record)
        for j in range(2):
            for p in writable:
                p.grad=torch.randn_like(p)
            opt.step()
        if i:
            handle.remove()
            assert record.n==2 and len(record.checks)==1
            x=record.checks[0]
            assert x["leakage"]<.001 and x["radius"]<=1.001 and x["relative_change"]>0
        out=owner.finish(observe,i+1833,remember=True)
        assert 0<=out["coverage"]<=1.0001
        assert owner.memory_bytes==response_size(i+1,setting)
    print(setting,len(layers),owner.memory_bytes,response_size(9,setting),out,x)


def main():
    torch.manual_seed(838283)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg=json.loads(Path("lock.json").read_text())
    model=resnet18(weights=None).eval()
    images=torch.randn(12,3,96,96)
    convs=[x for x in model.modules() if isinstance(x,nn.Conv2d)]
    y=torch.arange(12)
    inspect("vision",convs,lambda:measure(model(images),y))
    task=Language(Path.cwd().parent/"resources_v104",cfg["language"],device="cpu")
    task.reset(123456,765432)
    tokens=torch.randint(100,500,(12,7))
    lengths=torch.tensor([4,6,7]*4)
    inspect("language",task.blocks,lambda:measure(last_scores(task.model,tokens,lengths),y))
    assert all(not p.requires_grad and p._version==v for p,v in task.frozen)


if __name__=="__main__":
    main()
