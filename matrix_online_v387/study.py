"""One pass over a full stream. Evaluation boundaries never affect optimization."""
import json
import math
import os
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.resnet import BasicBlock
from records import here,load,out,validate,validate_inputs,verify

sys.path.insert(0,str(here.parent))
from matrix_balanced_v375.response_adam import ResponseAdam
from matrix_probe_v364.optimizer import gram_error
from matrix_reference_v383.sequence import Spin,verify_sequence
from matrix_window_v363.timing import state_bytes


def network():
    # Shared 100-way output, including unseen labels. No task-dependent BN behavior.
    layers=[nn.Conv2d(3,20,3,padding=1,bias=False),nn.BatchNorm2d(20),nn.ReLU()]
    before=20
    for channels in (20,40,80,160):
        down=None
        if before!=channels:
            down=nn.Sequential(nn.Conv2d(before,channels,1,stride=2,bias=False),nn.BatchNorm2d(channels))
        layers.extend([BasicBlock(before,channels,stride=1 if down is None else 2,downsample=down),
                       BasicBlock(channels,channels)])
        before=channels
    layers.extend([nn.AvgPool2d(4),nn.Flatten(),nn.Linear(640,100)])
    return nn.Sequential(*layers)


def indices(seed,stream):
    gen=np.random.RandomState(seed)
    data=np.stack([gen.permutation(600)+600*i for i in range(100)])
    training,held=data[:,100:],data[:,:100]
    assert np.array_equal(np.sort(data.ravel()),np.arange(60000))
    assert (training//600==np.arange(100)[:,None]).all() and (held//600==np.arange(100)[:,None]).all()
    if stream=="noise":
        train=gen.permutation(training.ravel()).reshape(10,5000)
        test=gen.permutation(held.ravel()).reshape(10,1000)
        order=None
    else:
        assert stream=="split"
        labels=gen.permutation(100).reshape(20,5)
        order=labels.ravel().tolist()
        train=np.stack([gen.permutation(training[k].ravel()) for k in labels])
        test=np.stack([gen.permutation(held[k].ravel()) for k in labels])
        for k,x,y in zip(labels,train,test):
            assert set(x//600)==set(k)==set(y//600)
    assert np.array_equal(np.sort(train.ravel()),np.sort(training.ravel()))
    assert np.array_equal(np.sort(test.ravel()),np.sort(held.ravel()))
    return train,test,order


def batch(pixels,idx,sd,gen):
    x=pixels.index_select(0,idx).float().div_(255.)
    if sd:
        x.add_(torch.randn(x.shape,device=x.device,generator=gen),alpha=sd).clamp_(0.,1.)
    return x.permute(0,3,1,2).contiguous(),idx//600


@torch.no_grad()
def evaluate(net,held,j,recent):
    net.eval()
    hits=[]
    bias=torch.zeros((),device="cuda",dtype=torch.long)
    for k,group in enumerate(held[:j+1]):
        correct=[]
        for x,y in group:
            z=net(x)
            assert z.shape==(len(y),100)
            pred=z.argmax(1)
            correct.append((pred==y).sum())
            if recent is not None and j==len(held)-1 and k<j:
                bias+=(pred[:,None]==recent[None,:]).any(dim=1).sum()
        hits.append(torch.stack(correct).sum())
    net.train()
    return torch.stack(hits).tolist(),int(bias) if recent is not None and j==len(held)-1 else None


def optimize(net,arm,p):
    lr=p["lr"]
    if arm=="response":
        opt=ResponseAdam(net.parameters(),lr=lr,seed=p["sketch_seed"])
        assert opt.param_groups[0]["gain"]==p["gain"]
    elif arm=="spin":
        opt=Spin(net,lr=lr,**p["spin"])
    else:
        assert arm=="continuous"
        opt=torch.optim.Adam(net.parameters(),lr=lr)
    g=opt.param_groups[0]
    assert (g["weight_decay"],g["betas"],g["eps"])==(0.,(.9,.999),1.e-8)
    assert list(map(id,g["params"]))==list(map(id,net.parameters()))
    return opt


def main():
    p=validate()
    i=int(os.environ["ROW"])
    stream,arm=p["jobs"][i]
    dest=out/f"run-{i}.json"
    assert not dest.exists() and torch.cuda.device_count()==1 and int(os.environ["DEVICE"])==4
    torch.cuda.set_per_process_memory_fraction(p["memory_fraction"])
    assert str(torch.cuda.get_device_properties(0).uuid).lower()==os.environ["CUDA_VISIBLE_DEVICES"].removeprefix("GPU-").lower()
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    assert torch.get_num_threads()==1
    if i==0:
        verify_sequence()
    seed=p["seed"]
    torch.manual_seed(seed)
    train,test,order=indices(seed,stream)
    inputs=load(here/"data/meta.json")
    validate_inputs(inputs)
    raw=np.load(here/"data/pixels.npy",mmap_mode="c",allow_pickle=False)
    assert list(raw.shape)==inputs["shape"] and str(raw.dtype)==inputs["dtype"]
    torch.cuda.reset_peak_memory_stats()
    pixels=torch.from_numpy(raw).cuda()
    train_idx=torch.from_numpy(train).cuda()
    test_idx=torch.from_numpy(test).cuda()
    sds=p["noise_sd"] if stream=="noise" else [0.]*20
    recent=None if order is None else torch.tensor(order[-5:],device="cuda")
    generator=torch.Generator(device="cuda").manual_seed(seed+10)
    independent=torch.Generator(device="cuda").manual_seed(seed+11)
    held=[[batch(pixels,x,sd,independent) for x in idx.split(50)] for idx,sd in zip(test_idx,sds,strict=True)]
    net=network().cuda().train()
    opt=optimize(net,arm,p)
    before=net[-1].weight.detach().clone()
    params=sum(x.numel() for x in net.parameters())
    stages=[]
    seen=torch.zeros((),dtype=torch.long,device="cuda")
    steps=0
    print("begin",i,params,flush=True)
    torch.cuda.synchronize()
    start=time.monotonic()
    for j,(group,sd) in enumerate(zip(train_idx,sds,strict=True)):
        loss_total=torch.zeros((),dtype=torch.double,device="cuda")
        for idx in group.split(p["batch_size"]):
            assert len(idx)==p["batch_size"]
            x,y=batch(pixels,idx,sd,generator)
            opt.zero_grad(set_to_none=True)
            logits=net(x)
            seen+=(logits.detach().argmax(1)==y).sum()
            loss=F.cross_entropy(logits,y)
            loss_total+=loss.detach()
            loss.backward()
            if not steps:
                first_loss=loss.item()
                first_norm=math.sqrt(sum((t.grad.double()**2).sum() for t in net.parameters()).item())
            opt.step()
            steps+=1
        hits,bias=evaluate(net,held,j,recent)
        avg=loss_total.item()/(len(group)//p["batch_size"])
        assert math.isfinite(avg)
        stages.append(dict(step=steps,n=test.shape[1],hits=hits,loss=avg))
        print("stage",i,steps,round(avg,5),round(time.monotonic()-start,3),flush=True)
    torch.cuda.synchronize()
    seconds=time.monotonic()-start
    history=state_bytes(opt)
    if arm=="spin":
        assert opt.steps==opt.fit==steps and not opt.active
        assert opt.evaluated==sum((len(held)-j)*len(k) for j,k in enumerate(held))
        history+=sum(x.numel()*x.element_size() for x in opt.slow+opt.fast)
    assert all(int(s["step"])==steps for s in opt.state.values())
    assert len(opt.state)==len(list(net.parameters()))
    result=dict(version=387,row=i,job=[stream,arm],model="Reduced-ResNet-18",seed=seed,inputs=inputs,
                steps=steps,train=int(train.size),test=int(test.size),epoch=1,gpu=4,params=params,
                history=history,peak=torch.cuda.max_memory_allocated(),seconds=seconds,
                tick=opt.param_groups[0].get("tick"),spin_steps=getattr(opt,"steps",None),
                gram=gram_error(opt) if arm=="response" else 0,online=int(seen),
                first_loss=first_loss,first_norm=first_norm,label_order=order,recent_predictions=bias,
                updated=int((net[-1].weight.detach()!=before).any(dim=1).sum()),stages=stages)
    tmp=dest.with_suffix(".checked")
    tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
    verify(i,tmp,p)
    tmp.replace(dest)
    print("done",i,round(seconds,2),flush=True)


if __name__=="__main__":
    main()
