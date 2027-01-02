"""A single shuffled index stream and one optimizer. No task-specific update hooks."""
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torchvision.models import resnet18

from records import validate, verify, out, here, old, load, positions
from schedule import build
sys.path.insert(0,str(here.parent))
from matrix_architecture_v384.network import Tiny
from matrix_balanced_v375.response_adam import ResponseAdam
from matrix_probe_v364.optimizer import gram_error
from matrix_window_v363.timing import state_bytes


def network(kind,seed):
    torch.manual_seed(seed)
    if kind=="resnet":
        net=resnet18(weights=None)
        checkpoint=Path(os.environ["BASE"])/"cache/hub/checkpoints/resnet18-f37072fd.pth"
        net.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True),strict=True)
        net.fc=torch.nn.Linear(512,65)
        head=net.fc
    else:
        assert kind=="deit"
        net=Tiny()
        head=net.head
    net=net.cuda()
    assert all(x.is_cuda and x.requires_grad and x.dtype==torch.float32 for x in net.parameters())
    return net,head


def mode(net):
    net.train()
    for m in net.modules():
        if isinstance(m,torch.nn.modules.batchnorm._BatchNorm):
            m.eval()


class Images:
    def __init__(self,seed,o):
        y,ids,flips,te,self.info=build(load(old/"data/index.json"),seed,o)
        self.test=[torch.from_numpy(x).cuda() for x in te]
        self.targets=torch.from_numpy(y).cuda()
        self.ids=torch.from_numpy(ids).cuda()
        self.flip=torch.from_numpy(flips).cuda()
        self.mean=torch.tensor([.485,.456,.406],device="cuda").view(1,3,1,1)
        self.std=torch.tensor([.229,.224,.225],device="cuda").view(1,3,1,1)
        # Copy-on-write mapping protects the original. All subsequent indexing is on device.
        pixels=np.load(old/"data/pixels.npy",mmap_mode="c")
        assert pixels.dtype==np.uint8 and pixels.shape==(15588,224,224,3)
        self.raw=torch.from_numpy(pixels).cuda()

    def batch(self,idx,flip=None):
        x=self.raw.index_select(0,idx)
        if flip is not None:
            x=torch.where(flip.view(-1,1,1,1),x.flip(2),x)
        x=x.permute(0,3,1,2).contiguous().float().div_(255.).sub_(self.mean).div_(self.std)
        return x,self.targets.index_select(0,idx)

    def __iter__(self):
        for lo in range(0,len(self.ids),128):
            yield self.batch(self.ids[lo:lo+128],self.flip[lo:lo+128])

    @torch.inference_mode()
    def evaluate(self,net,domains):
        net.eval()
        hits=[]
        for d in domains:
            count=torch.zeros((),device="cuda",dtype=torch.long)
            for idx in self.test[d].split(128):
                x,y=self.batch(idx)
                logits=net(x)
                assert logits.dtype==torch.float32
                count.add_((logits.argmax(1)==y).sum())
            hits.append(int(count))
        mode(net)
        return hits


def run(i,p):
    seed,o,m,a=p["jobs"][i]
    dest=out/f"run-{i}.json"
    assert not dest.exists() and int(os.environ["DEVICE"])==p["device"]==4
    assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
    uid=str(torch.cuda.get_device_properties(0).uuid).lower()
    assert uid==os.environ["CUDA_VISIBLE_DEVICES"].removeprefix("GPU-").lower()
    torch.cuda.set_per_process_memory_fraction(p["memory_fraction"])
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    start=time.monotonic()
    print("begin",i,flush=True)
    data=Images(seed,o)
    net,head=network(m,seed)
    mode(net)
    params=list(net.parameters())
    bn=[(b,b.clone()) for b in net.buffers()]
    head0=head.weight.detach().clone()
    ctor=torch.optim.Adam if a=="continuous" else ResponseAdam
    opt=ctor(params,lr=p["lr"])
    plan=positions(o)
    cuts=set(plan)
    seq=data.info["order"]
    gram=[]
    stages=[]
    seen=0
    correct=torch.zeros((),dtype=torch.long,device="cuda")
    loss_total=torch.zeros((),dtype=torch.float64,device="cuda")
    for step,(x,y) in enumerate(data,1):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits=net(x)
            loss=F.cross_entropy(logits,y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,p["clip"])
        if step==1:
            first=float(torch.linalg.vector_norm(torch.stack([x.grad.norm() for x in params])))
            head_grad=float(head.weight.grad.norm())
        opt.step()
        correct.add_((logits.detach().argmax(1)==y).sum())
        seen+=len(y)
        loss_total.add_(loss.detach().double()*len(y))
        if step in cuts:
            assert all(int(opt.state[x]["step"])==step for x in params)
            assert all(torch.equal(b,start_bn) for b,start_bn in bn)
            assert torch.stack([torch.isfinite(v).all() for v in params]).all()
            if a=="response":
                assert opt.param_groups[0]["tick"]==step
                gram.append(gram_error(opt))
                assert max(gram)<.001
            domains=seq if o==-1 else seq[:len(stages)+1]
            hits=data.evaluate(net,domains)
            stages.append(dict(step=step,samples=seen,test_domains=domains,hits=hits,
                               loss=float(loss_total)/seen))
            print("stage",len(stages),step,round(time.monotonic()-start,2),flush=True)
    assert len(stages)==4 and torch.all((head.weight-head0).norm(dim=1)>0)
    torch.cuda.synchronize()
    r=dict(**data.info,row=i,job=p["jobs"][i],version=p["version"],gpu=p["device"],
           steps=step,samples=seen,first_grad=first,head_grad=head_grad,
           online_hits=int(correct),stages=stages,history=state_bytes(opt),objects=len(params),
           tick=opt.param_groups[0].get("tick"),max_gram=max(gram,default=0.),
           peak=torch.cuda.max_memory_allocated(),params=sum(v.numel() for v in params),
           elapsed=time.monotonic()-start)
    tmp=dest.with_suffix(".checked")
    tmp.write_text(json.dumps(r,allow_nan=False)+"\n")
    verify(i,tmp,p)
    tmp.replace(dest)
    print("done",i,round(r["elapsed"],2),flush=True)


if __name__=="__main__":
    run(int(os.environ["ROW"]),validate())
