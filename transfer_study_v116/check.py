"""Exercise the hook, checkpoint-free memory size and actual modules on synthetic inputs."""
from pathlib import Path
import json
import torch
from torch import nn
import os
from torchvision.models import resnet18

os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",
                  TOKENIZERS_PARALLELISM="false")
from analyze import response_size
from transfer_study_v116.run import Controller, Language
from language import last_scores


def cross(layers,observe,width,setting,lengths,mode="joint",actual=True):
    ctrl=Controller(layers,mode)
    params=[p for l in layers for p in l.parameters() if p.requires_grad]
    for task in range(2):
        opt=torch.optim.Adam(params,lr=.0002 if lengths is not None else .000025)
        ctrl.start(opt,interval=1)
        for step in range(2):
            for p in params:
                p.grad=torch.randn_like(p)
            torch.nn.utils.clip_grad_norm_(params,1.)
            opt.step()
        if task:
            assert ctrl.count==2 and len(ctrl.checks)==2
            check=ctrl.checks[-1]
            assert check["radius"]<1.005 and check["slack"]>-.01
            assert mode=="free" or check["gain_error"]<.005
            assert check["flexible"]>=-1.e-5
        summary=ctrl.finish(observe,width,2,lengths,831+task,save=True)
        assert not opt._optimizer_step_pre_hooks and not opt._optimizer_step_post_hooks
        if mode!="random":
            assert summary["coverage"]>.999
        if actual:
            assert ctrl.memory_bytes==response_size(task+1,setting)
    if actual:
        print(setting,mode,ctrl.memory_bytes,response_size(9,setting),check)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.manual_seed(8731)
    torch.use_deterministic_algorithms(True)
    # Use small matrices to exercise all ablations.
    seq=nn.Sequential(nn.Linear(64,32,bias=False),nn.Tanh(),nn.Linear(32,25,bias=False))
    a=torch.randn(20,64)
    for name in ("joint","local","random","step","free"):
        cross((seq[0],seq[2]),lambda:seq(a),10,"vision",None,name,False)
    # Real dimensions, including the first 7 x 7 convolution.
    model=resnet18(weights=None).eval()
    ims=torch.randn(20,3,96,96)
    convs=[m for m in model.modules() if isinstance(m,nn.Conv2d)]
    cross(convs,lambda:model(ims),10,"vision",None)
    from language import Factor
    layers=nn.Sequential(Factor(nn.Linear(64,64,bias=False).requires_grad_(False),8,16),
                         Factor(nn.Linear(64,32,bias=False).requires_grad_(False),8,16))
    x=torch.randn(30,6,64)
    for name in ("local","random","step","free","factor"):
        cross(layers,lambda:layers(x),15,"language",torch.tensor([4,5,6]*10),name,False)
    task=Language(Path.cwd().parent/"resources_v104",json.loads(Path("lock.json").read_text())["language"],device="cpu")
    tokens=torch.randint(100,500,(30,7))
    lengths=torch.tensor([4,6,7]*10)
    cross(task.blocks,lambda:last_scores(task.model,tokens,lengths),15,"language",lengths)
    assert all(not p.requires_grad and p._version==v for p,v in task.frozen)
