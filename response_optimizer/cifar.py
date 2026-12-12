"""Ten-task CIFAR-100 protocol shared by confirmation and locked evaluation."""
from contextlib import contextmanager
from pathlib import Path
import json
import os
import pickle
import shutil
from statistics import mean
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

OUT = Path.cwd()
BASE = Path(os.environ["BASE"])


def record(name, data):
    used = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    if used > 1_990_000_000 or shutil.disk_usage(OUT).free < 100_000_000:
        raise RuntimeError("storage budget")
    path = OUT / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False)+"\n")
    tmp.replace(path)


def now():
    torch.cuda.synchronize()
    return time.monotonic()


@contextmanager
def strict():
    a, b = torch.backends.cudnn, torch.backends.cuda.matmul
    saved = a.allow_tf32, b.allow_tf32
    a.allow_tf32 = b.allow_tf32 = False
    try:
        yield
    finally:
        a.allow_tf32, b.allow_tf32 = saved


class Images:
    def __init__(self, file):
        with (OUT/"data"/file).open("rb") as stream:
            raw = pickle.load(stream, encoding="bytes")
        self.labels = np.asarray(raw[b"fine_labels"])
        assert np.array_equal(np.bincount(self.labels), np.full(100, 500 if file=="train" else 100))
        self.x = torch.from_numpy(raw[b"data"].reshape(-1, 3, 32, 32)).cuda()
        self.y = torch.as_tensor(self.labels, device="cuda")
        self.mean = torch.tensor([.485,.456,.406], device="cuda").view(1,3,1,1)
        self.std = torch.tensor([.229,.224,.225], device="cuda").view(1,3,1,1)

    def batches(self, ids, seed=None):
        gen = None
        if seed is not None:
            gen = torch.Generator(device="cuda").manual_seed(seed)
            ids = ids[torch.randperm(len(ids), device="cuda", generator=gen)]
        for idx in ids.split(128):
            x = self.x[idx].float()/255
            if gen is not None:
                mask = torch.rand(len(x), device="cuda", generator=gen)<.5
                x = torch.where(mask[:,None,None,None], x.flip((-1,)), x)
            x = F.interpolate(x, size=(96,96), mode="bilinear", align_corners=False)
            yield (x-self.mean)/self.std, self.y[idx]

    def groups(self, classes, mask=None):
        if mask is None:
            mask = np.ones(len(self.labels), dtype=bool)
        return [torch.tensor(np.flatnonzero(np.isin(self.labels,g) & mask), device="cuda")
                for g in classes]


class Sequence:
    def __init__(self, train, order, test=None):
        self.order = order
        self.classes = np.random.default_rng(order).permutation(100).reshape(10, 10)
        self.lut = torch.as_tensor(np.argsort(self.classes.ravel()), device="cuda")
        self.train = train
        if test is None:
            self.evalset = train
            rng = np.random.default_rng(528136)
            hold = np.zeros(len(train.labels), dtype=bool)
            for c in range(100):
                hold[rng.permutation(np.where(train.labels==c)[0])[:50]] = True
            self.fit = train.groups(self.classes, ~hold)
            self.valid = train.groups(self.classes, hold)
            self.split = "development"
        else:
            self.evalset = test
            self.fit = train.groups(self.classes)
            self.valid = test.groups(self.classes)
            self.split = "official"
        self.steps = (len(self.fit[0])+127)//128
        assert all(len(g)==(4500 if test is None else 5000) for g in self.fit)
        assert all(len(g)==(500 if test is None else 1000) for g in self.valid)

    @torch.no_grad()
    def evaluate(self, model, g):
        ids = self.valid[:g+1]
        values = [capture(model, self.evalset, i) for i in ids]
        x, raw = [torch.cat(parts) for parts in zip(*values)]
        return x, raw, self.lut[self.evalset.y[torch.cat(ids)]]


def initialize(seed):
    torch.manual_seed(seed)
    model = resnet18(weights=None)
    state = torch.load(BASE/"cache/hub/checkpoints/resnet18-f37072fd.pth",
                       map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.fc = nn.Linear(model.fc.in_features, 100)
    return model.cuda()


@torch.no_grad()
def expand(model, known, seed):
    old = model.fc
    assert known==0 or old.out_features==known
    with torch.random.fork_rng(devices=[]):
        gen = torch.Generator().manual_seed(seed+known)
        head = nn.Linear(old.in_features, known+10)
        nn.init.kaiming_uniform_(head.weight, nonlinearity="linear", generator=gen)
        nn.init.zeros_(head.bias)
    head = head.cuda()
    if known:
        head.weight[:known].copy_(old.weight)
        head.bias[:known].copy_(old.bias)
    model.fc = head


def epoch(model, opt, seq, g, seed, ep):
    model.train()
    for layer in model.modules():
        if isinstance(layer, nn.modules.batchnorm._BatchNorm):
            layer.eval()
    k = 10*g
    count = 0
    for x, y in seq.train.batches(seq.fit[g], seed*10000+g*100+ep):
        opt.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            assert logits.shape[1]==k+10
            loss = F.cross_entropy(logits[:, k:], seq.lut[y]-k)
        loss.backward()
        if k and ep==0 and count==0:
            for p in model.fc.parameters():
                assert torch.count_nonzero(p.grad[:k])==0
            assert model.fc.weight.grad[k:].abs().sum()>0
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        count += 1
    assert count==seq.steps


@torch.no_grad()
def capture(model, data, ids):
    model.eval()
    features, logits = [], []
    handle = model.fc.register_forward_pre_hook(lambda _, inputs: features.append(inputs[0].float()))
    try:
        for x, _ in data.batches(ids):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits.append(model(x).float())
    finally:
        handle.remove()
    return torch.cat(features), torch.cat(logits)


def score(z, y):
    n = z.shape[1]//10
    assert z.shape[1]==10*n and torch.isfinite(z).all()
    group = y//10
    assert torch.equal(group.reshape(n,-1)[:,0], torch.arange(n,device=y.device))
    assert (group.reshape(n,-1)==group.reshape(n,-1)[:,:1]).all()
    predicted = z.argmax(1)
    local = z.reshape(len(y), n, 10)[torch.arange(len(y),device=y.device), group].argmax(1)
    counts = torch.stack((predicted==y, local==y%10, predicted//10!=group), 1)
    return [dict(zip(("seen", "within", "cross"), [100*c/(len(y)//n) for c in row]))
            for row in counts.reshape(n, -1, 3).sum(1).tolist()]


def metrics(matrix):
    scores = [[a["seen"] for a in row] for row in matrix]
    n = len(scores)
    assert [len(row) for row in scores]==list(range(1, n+1))
    diag = [row[-1] for row in scores]
    old = scores[-1][:-1]
    return dict(acc=mean(scores[-1]), aaa=mean(mean(row) for row in scores),
                af=mean(max(row[i] for row in scores[i:])-v for i,v in enumerate(old)) if old else 0.,
                bwt=mean(v-diag[i] for i,v in enumerate(old)) if old else 0.,
                plasticity=mean(diag), last=diag[-1], old=mean(old) if old else None,
                within=mean(x["within"] for x in matrix[-1]),
                cross=mean(x["cross"] for x in matrix[-1]))
