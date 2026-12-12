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
from run import Control,Language
from language import last_scores


@torch.no_grad()
def inspect(setting,layers,observe,lengths=None):
    owner=Control(layers)
    for i in range(2):
        owner.begin(observe,lengths)
        for layer in layers:
            for p in layer.parameters():
                if p.requires_grad:
                    p.add_(.0001*torch.randn_like(p))
        evidence=owner.commit()
        owner.finish(observe,lengths)
        if i:
            assert evidence["gap"]<=2e-6 and evidence["rounding"]<.001
            assert not evidence["unchanged"]
        else:
            assert not evidence
        assert owner.retained==response_size(i+1,setting,"balanced")
    print(setting,len(layers),owner.retained,evidence["gap"],evidence["rounding"])


def main():
    torch.manual_seed(838283)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg=json.loads(Path("lock.json").read_text())
    model=resnet18(weights=None).eval()
    images=torch.randn(12,3,96,96)
    convs=[x for x in model.modules() if isinstance(x,nn.Conv2d)]
    inspect("vision",convs,lambda:model(images))
    task=Language(Path.cwd().parent/"resources_v104",cfg["language"],device="cpu")
    task.reset(123456,765432)
    tokens=torch.randint(100,500,(12,7))
    lengths=torch.tensor([4,6,7]*4)
    inspect("language",task.blocks,lambda:last_scores(task.model,tokens,lengths),lengths)
    assert all(not p.requires_grad and p._version==v for p,v in task.frozen)


if __name__=="__main__":
    main()
