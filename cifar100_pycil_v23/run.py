"""Run from a sibling of the deployed CIFAR v21 and PACS spectral experiment."""
import copy
import importlib.util
from pathlib import Path
from statistics import mean

import torch
from torch import nn
from torch.nn import functional as F

OUT = Path.cwd()
spec = importlib.util.spec_from_file_location('base', OUT.parent/'cifar100_two_task_v21/run.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
core = base.core


@torch.no_grad()
def expand(model, known):
    old = model.fc
    assert known == 0 or old.out_features == known
    with torch.random.fork_rng(devices=[]):
        gen = torch.Generator().manual_seed(base.SEED + known)
        head = nn.Linear(old.in_features,known+10)
        nn.init.kaiming_uniform_(head.weight, nonlinearity='linear',generator=gen)
        nn.init.zeros_(head.bias)
    head = head.cuda()
    if known:
        head.weight[:known].copy_(old.weight)
        head.bias[:known].copy_(old.bias)
    model.fc = head


def mapping(data,order):
    labels = torch.cat([data.groups[i] for i in order])
    lut = torch.full((100,),-1,device='cuda',dtype=torch.long)
    lut[labels] = torch.arange(len(labels),device='cuda')
    assert len(labels.unique()) == len(labels)
    return lut


@torch.no_grad()
def evaluate(model,data,group,lut,offset):
    model.eval()
    total = torch.zeros(3,device='cuda',dtype=torch.long)
    for x,y in data.batches(data.decision[group]):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out = model(x)
        target = lut[y]
        pred = out.argmax(1)
        local = out[:,offset:offset+10].argmax(1)+offset
        total += torch.stack(((pred==target).sum(),(local==target).sum(),
                              ((pred<offset)|(pred>=offset+10)).sum()))
    a,b,c = total.tolist()
    n = len(data.decision[group])
    assert n==500 and a<=b and a+c<=n
    return dict(seen=100*a/n,task=100*b/n,cross=100*c/n,n=n)


def epoch(model,opt,data,group,lut,known,ep,layers=(),arm='adam'):
    core.train_mode(model)
    active = 0
    steps = 0
    for x,y in data.batches(data.train[group],base.SEED*10000+known//10*100+ep):
        opt.zero_grad()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits = model(x)
            assert logits.shape[1] == known+10
            target = lut[y]-known
            loss = F.cross_entropy(logits[:,known:],target)
        loss.backward()
        if known and ep==0 and steps==0:
            assert torch.count_nonzero(model.fc.weight.grad[:known])==0
            assert torch.count_nonzero(model.fc.bias.grad[:known])==0
            assert model.fc.weight.grad[known:].abs().sum()>0
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if arm != 'adam':
            with base.spectral.previous.strict_fp32():
                active += bool(base.spectral.project(layers,arm))
        steps += 1
    return dict(steps=steps,active=active)


def save(model,name):
    core.budget(50_000_000)
    path=OUT/name
    tmp=path.with_suffix('.part')
    torch.save(model.state_dict(),tmp)
    tmp.replace(path)


def pair(data,old):
    new=1-old
    lut=mapping(data,[old,new])
    model=base.model_init()
    expand(model,0)
    path=OUT/f'prefix-{old}.pt'
    if path.exists():
        model.load_state_dict(torch.load(path,weights_only=True))
    else:
        opt=torch.optim.Adam(model.parameters(),lr=base.LR)
        for ep in range(15):
            epoch(model,opt,data,old,lut,0,ep)
        save(model,path.name)
    switch=evaluate(model,data,old,lut,0)
    with base.spectral.previous.strict_fp32():
        layers,info=base.spectral.write(model,data,data.train[old])
    core.record(f'write-{old}.json',info)
    layers=[l for l in layers if l.module is not model.fc]
    expand(model,10)
    fixed20=evaluate(model,data,old,lut,0)
    start=copy.deepcopy(model.state_dict())
    for arm in ('adam','hard','soft'):
        file=f'{old}-{arm}.json'
        if (OUT/file).exists():
            continue
        model.load_state_dict(start)
        opt=torch.optim.Adam(model.parameters(),lr=base.LR)
        curve=[]
        for ep in range(15):
            row=epoch(model,opt,data,new,lut,10,ep,layers,arm)
            row.update(old=evaluate(model,data,old,lut,0),new=evaluate(model,data,new,lut,10))
            curve.append(row)
        assert torch.equal(model.fc.weight[:10],start['fc.weight'][:10])
        assert torch.equal(model.fc.bias[:10],start['fc.bias'][:10])
        if old==0 and arm=='adam':
            save(model,'stage2.pt')
        core.record(file,dict(switch=switch,fixed20=fixed20,curve=curve,old_head_unchanged=True))
        print('pair',old,arm,switch['seen'],curve[-1]['old']['seen'],curve[-1]['new']['seen'],flush=True)


def main():
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    data=base.Images(tasks=10)
    for old in (0,1):
        if not all((OUT/f'{old}-{a}.json').exists() for a in ('adam','hard','soft')):
            pair(data,old)
    lut=mapping(data,range(10))
    model=base.model_init()
    model.fc=nn.Linear(model.fc.in_features,20).cuda()
    model.load_state_dict(torch.load(OUT/'stage2.pt',weights_only=True))
    matrix=[]
    for group in range(2,10):
        known=10*group
        expand(model,known)
        opt=torch.optim.Adam(model.parameters(),lr=base.LR)
        for ep in range(15):
            epoch(model,opt,data,group,lut,known,ep)
        row=[evaluate(model,data,i,lut,10*i) for i in range(group+1)]
        matrix.append(row)
        core.record('continuation.json',matrix)
        print('stage',group+1,round(mean(r['seen'] for r in row),2),flush=True)


if __name__=='__main__':
    main()
