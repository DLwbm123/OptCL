"""Two-order, paired CIFAR-100 class-incremental diagnostic on GPU 5."""
import importlib.util
import json
import pickle
import time
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

OUT = Path.cwd()
spec = importlib.util.spec_from_file_location('spectral', OUT.parent/'pacs_spectral_v20/run.py')
spectral = importlib.util.module_from_spec(spec)
spec.loader.exec_module(spectral)
core = spectral.core
SEED = 316100
BATCH = 128
LR = 2.5e-5


class Images:
    def __init__(self, tasks=2):
        with (OUT/'data/train').open('rb') as stream:
            raw = pickle.load(stream, encoding='bytes')
        labels = np.array(raw[b'fine_labels'])
        assert np.array_equal(np.bincount(labels), np.full(100, 500))
        self.x = torch.from_numpy(raw[b'data'].reshape(-1,3,32,32)).cuda()
        self.y = torch.as_tensor(labels,device='cuda')
        classes = np.random.default_rng(42).permutation(100).reshape(tasks,-1)
        self.groups = [torch.as_tensor(g,device='cuda') for g in classes]
        rng = np.random.default_rng(528136)
        holdout = np.zeros(len(labels), dtype=bool)
        for c in range(100):
            holdout[rng.permutation(np.where(labels==c)[0])[:50]] = True
        self.train, self.decision = [], []
        for g in classes:
            is_group = np.isin(labels,g)
            self.train.append(torch.tensor(np.flatnonzero(is_group & ~holdout),device='cuda'))
            self.decision.append(torch.tensor(np.flatnonzero(is_group & holdout),device='cuda'))
        self.mean = torch.tensor([.485,.456,.406],device='cuda').view(1,3,1,1)
        self.std = torch.tensor([.229,.224,.225],device='cuda').view(1,3,1,1)
        core.record('split.json',dict(classes=classes.tolist(),holdout_per_class=50,train_per_class=450,
                                      split_seed=528136,model_seed=SEED))

    def batches(self, ids, seed=None):
        gen = None
        if seed is not None:
            gen = torch.Generator(device='cuda').manual_seed(seed)
            ids = ids[torch.randperm(len(ids),device='cuda',generator=gen)]
        for index in ids.split(BATCH):
            x = self.x[index].float()/255
            if gen is not None:
                mask = torch.rand(len(x),device='cuda',generator=gen)<.5
                x = torch.where(mask[:,None,None,None],x.flip((-1,)),x)
            x = F.interpolate(x, size=(96,96),mode='bilinear',align_corners=False)
            yield (x-self.mean)/self.std,self.y[index]


def model_init():
    torch.manual_seed(SEED)
    model = resnet18(weights=None)
    model.load_state_dict(torch.load(core.BASE/'cache/hub/checkpoints/resnet18-f37072fd.pth',
                                     map_location='cpu',weights_only=True))
    model.fc = nn.Linear(model.fc.in_features,100)
    return model.cuda()


@torch.no_grad()
def evaluate(model,data,group):
    model.eval()
    classes = data.groups[group]
    belongs = torch.zeros(100,device='cuda',dtype=torch.bool)
    belongs[classes] = True
    counts = torch.zeros(3,device='cuda',dtype=torch.long)
    for x,y in data.batches(data.decision[group]):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits = model(x)
        pred = logits.argmax(1)
        # Mask in place on a copy, preserving the global tie-break ordering.
        within = logits.masked_fill(~belongs, -torch.inf).argmax(1)
        counts += torch.stack(((pred==y).sum(),(within==y).sum(),(~belongs[pred]).sum()))
    n = len(data.decision[group])
    a,b,c = counts.tolist()
    assert a <= b and a+c <= n
    return dict(global_acc=100*a/n,within_acc=100*b/n,cross_pct=100*c/n,n=n)


def train_epoch(model,opt,data,group,stage,epoch,layers=None,arm='adam'):
    core.train_mode(model)
    steps = active = 0
    for batch in data.batches(data.train[group], SEED*10000 + stage*100 + epoch):
        core.step(model,opt,batch)
        if arm != 'adam':
            with spectral.previous.strict_fp32():
                active += bool(spectral.project(layers,arm))
        steps += 1
    return dict(steps=steps,active=active)


def prefix(model,data,old):
    target = OUT/f'prefix-{old}.pt'
    if not target.exists():
        opt = torch.optim.Adam(model.parameters(),lr=LR)
        curve = []
        for ep in range(15):
            train_epoch(model,opt,data,old,0,ep)
            curve.append(evaluate(model,data,old))
            if ep in (0,4,14):
                print('prefix',old,ep+1,curve[-1],flush=True)
        state = dict(model=model.state_dict(),switch=curve[-1],curve=curve,
                     cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())
        core.budget(50_000_000)
        tmp = target.with_suffix('.part')
        torch.save(state,tmp)
        tmp.replace(target)
    state = torch.load(target,weights_only=True)
    model.load_state_dict(state['model'])
    core.record(f'prefix-{old}.json',dict(curve=state['curve']))
    return state


def main():
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    data = Images()
    for old in (0,1):
        new = 1-old
        arms = [a for a in ('adam','hard','soft') if not (OUT/f'{old}-{a}.json').exists()]
        if not arms:
            continue
        model = model_init()
        state = prefix(model,data,old)
        start = spectral.now()
        with spectral.previous.strict_fp32():
            layers,info = spectral.write(model,data,data.train[old])
        core.record(f'write-{old}.json',dict(layers=info,seconds=spectral.now()-start))
        for arm in arms:
            model.load_state_dict(state['model'])
            torch.set_rng_state(state['cpu'])
            torch.cuda.set_rng_state(state['cuda'])
            opt = torch.optim.Adam(model.parameters(),lr=LR)
            curve = []
            for ep in range(15):
                row = train_epoch(model,opt,data,new,1,ep,layers,arm)
                row.update(old=evaluate(model,data,old),new=evaluate(model,data,new))
                curve.append(row)
                if ep in (0,4,14):
                    print('suffix',old,arm,ep+1,row['old']['global_acc'],row['new']['global_acc'],flush=True)
            core.record(f'{old}-{arm}.json',dict(old=old,arm=arm,switch=state['switch'],curve=curve,
                        forgetting=state['switch']['global_acc']-curve[-1]['old']['global_acc'],
                        new_auc=mean(r['new']['global_acc'] for r in curve)))


if __name__=='__main__':
    main()
