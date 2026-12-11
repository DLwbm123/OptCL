"""Run beside the deployed v16/v17/v19 directories, using the v17 start.sh."""
import copy
import importlib.util
import random
import time
from pathlib import Path
from statistics import mean

import numpy as np
import scipy.linalg
from scipy.optimize import brentq
import torch
from torch import nn
from torch.nn import functional as F

OUT = Path.cwd()
spec = importlib.util.spec_from_file_location('previous', OUT.parent/'pacs_margin_v19/run.py')
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
core = previous.core
RHO = .2
TYPES = (nn.Conv2d, nn.Linear, nn.BatchNorm2d)


def now():
    torch.cuda.synchronize()
    return time.monotonic()


def params(m):
    if isinstance(m, nn.BatchNorm2d):
        return torch.stack((m.weight, m.bias), 1)
    w = m.weight.flatten(1)
    return torch.cat((w, m.bias[:, None]), 1) if m.bias is not None else w


def patches(m, x):
    if isinstance(m, nn.Conv2d):
        assert m.groups == 1 and m.padding_mode == 'zeros'
        x = F.unfold(x, m.kernel_size, m.dilation, m.padding, m.stride).transpose(1, 2)
    x = x.reshape(-1, x.shape[-1])
    return F.pad(x, (0, 1), value=1.) if m.bias is not None else x


def normalized(m, x):
    return (x - m.running_mean[None,:,None,None]) * (m.running_var + m.eps).rsqrt()[None,:,None,None]


def coefficient(w, q):
    return (w.unsqueeze(1) @ q).squeeze(1) if q.ndim == 3 else w @ q


def multiplier(e, energy, limit):
    def residual(mu):
        return (energy / (1 + mu * e)**2).sum() - limit
    hi = 1.
    while residual(hi) > 0:
        hi *= 2
    return brentq(residual, 0., hi, xtol=1e-14)


class Layer:
    def __init__(self, name, module):
        self.name, self.module = name, module
        self.bn = isinstance(module, nn.BatchNorm2d)
        self.n = 0
        self.gram = None
        self.response = torch.zeros((), device='cuda', dtype=torch.float64)

    def observe(self, m, args, output):
        x = args[0]
        n = output.numel() // output.shape[1]
        self.n += n
        self.response += output.square().sum(dtype=torch.float64)
        if self.bn:
            z = normalized(m, x)
            a = z.sum((0,2,3), dtype=torch.float64)
            b = z.square().sum((0,2,3), dtype=torch.float64)
            g = torch.stack((b, a, a, torch.full_like(a, n)), 1).reshape(-1,2,2)
            self.gram = g if self.gram is None else self.gram + g
        else:
            x = patches(m, x)
            assert len(x) == n
            if self.gram is None:
                self.gram = x.T @ x
            else:
                self.gram.addmm_(x.T, x)

    def finish(self):
        cov = (self.gram / self.n).cpu().double().numpy()
        if self.bn:
            e, q = np.linalg.eigh(cov)
            trace = cov.trace(axis1=1, axis2=2).sum()
        else:
            d = len(cov)
            e, q = scipy.linalg.eigh(cov, subset_by_index=(max(d-32,0),d-1))
            trace = cov.trace()
        self.e = torch.tensor(e.clip(min=0), device='cuda', dtype=torch.float32)
        self.q = torch.tensor(q.copy(), device='cuda', dtype=torch.float32).contiguous()
        self.target = coefficient(params(self.module), self.q)
        self.scale = float(self.response / self.n)
        assert self.scale > 0
        self.ecpu = self.e.cpu().double().numpy()
        info = dict(trace_fraction=float(e.sum()/trace), scale=self.scale, count=self.n,
                    rank=self.q.shape[-1], bn=self.bn,
                    bytes=sum(t.nbytes for t in (self.e,self.q,self.target))+self.ecpu.nbytes+8)
        self.gram = self.response = None
        return info

    def offset(self):
        return coefficient(params(self.module), self.q) - self.target

    def energies(self, diff):
        sq = diff.square()
        return (sq if self.bn else sq.sum(0)) * self.e

    def correct(self, diff, mu):
        if mu is not None:
            factor = mu * self.e
            diff = diff * (factor / (1 + factor))
        delta = ((self.q @ diff.unsqueeze(-1)).squeeze(-1) if self.bn else diff @ self.q.T)
        m = self.module
        if self.bn:
            m.weight.sub_(delta[:,0])
            m.bias.sub_(delta[:,1])
        else:
            m.weight.sub_(delta[:,:m.weight[0].numel()].reshape_as(m.weight))
            if m.bias is not None:
                m.bias.sub_(delta[:,-1])


@torch.no_grad()
def write(model, data, train):
    layers = [Layer(name, m) for name,m in model.named_modules() if isinstance(m, TYPES)]
    assert {id(p) for l in layers for p in l.module.parameters()} == {id(p) for p in model.parameters() if p.requires_grad}
    hooks = [l.module.register_forward_hook(l.observe) for l in layers]
    try:
        model.eval()
        for x,_ in data.batches(train):
            model(x)
    finally:
        for h in hooks:
            h.remove()
    info = {l.name:l.finish() for l in layers}
    return layers, info


@torch.no_grad()
def project(layers, arm):
    offsets = [l.offset() for l in layers]
    if arm == 'hard':
        for l,d in zip(layers, offsets):
            l.correct(d, None)
        return list(range(len(layers)))
    energies = [l.energies(d) for l,d in zip(layers, offsets)]
    active = torch.stack([g.sum() > RHO**2*l.scale for l,g in zip(layers,energies)]).nonzero().flatten().tolist()
    for i in active:
        l = layers[i]
        mu = multiplier(l.ecpu, energies[i].cpu().double().numpy(), RHO**2*l.scale)
        l.correct(offsets[i], mu)
    return active


@torch.no_grad()
def audit(ref, model, layers, data, decision):
    # Only this evaluation function sees held-out examples and the reference model.
    sums = torch.zeros(len(layers),2,device='cuda',dtype=torch.float64)
    ref_modules = dict(ref.named_modules())
    hooks = []
    def hook(i, m):
        def observe(old, args, output):
            x = args[0]
            if isinstance(m, nn.BatchNorm2d):
                direct = normalized(old,x)*(m.weight-old.weight)[None,:,None,None] + (m.bias-old.bias)[None,:,None,None]
            elif isinstance(m, nn.Conv2d):
                direct = m._conv_forward(x, m.weight-old.weight, None if m.bias is None else m.bias-old.bias)
            else:
                direct = F.linear(x, m.weight-old.weight, None if m.bias is None else m.bias-old.bias)
            sums[i,0] += direct.square().sum(dtype=torch.float64)
            sums[i,1] += output.square().sum(dtype=torch.float64)
        return observe
    for i,l in enumerate(layers):
        hooks.append(ref_modules[l.name].register_forward_hook(hook(i,l.module)))
    correct = lost = gained = 0
    try:
        model.eval()
        for x,y in data.batches(decision):
            before = ref(x).argmax(1) == y
            after = model(x).argmax(1) == y
            correct += before.sum()
            lost += (before & ~after).sum()
            gained += (~before & after).sum()
    finally:
        for h in hooks:
            h.remove()
    retained = [float((l.energies(l.offset()).sum()/l.scale).sqrt()) for l in layers]
    full = (sums[:,0]/sums[:,1].clamp_min(1e-30)).sqrt().tolist()
    return dict(base_correct=int(correct),lost=int(lost),gained=int(gained),n=len(decision[1]),
                retained=retained,full=full)


@torch.no_grad()
def checks():
    conv = nn.Conv2d(3,4,3,stride=2,padding=1).cuda()
    x = torch.randn(3,3,9,8,device='cuda')
    y = conv(x)
    z = patches(conv,x)
    err = float((z @ params(conv).T - y.permute(0,2,3,1).reshape(-1,4)).abs().max())
    bn = nn.BatchNorm2d(3).cuda().eval()
    bn.running_mean.uniform_(-1,1)
    bn.running_var.uniform_(.3,1.5)
    l = Layer('bn',bn)
    old = bn(x)
    l.observe(bn,(x,),old)
    l.finish()
    bn.weight.add_(.2)
    bn.bias.sub_(.12)
    bn_err = abs(float(l.energies(l.offset()).sum()) - float((bn(x)-old).square().sum()/l.n))
    linear = nn.Linear(2,1,bias=False).cuda()
    linear.weight.fill_(1)
    item = Layer('test',linear)
    v = torch.diag(torch.tensor([3.,1.],device='cuda'))
    item.observe(linear,(v,),linear(v))
    item.finish()
    linear.weight.add_(.01)
    candidate = linear.weight.clone()
    assert project([item],'soft') == [] and torch.equal(candidate,linear.weight)
    linear.weight.add_(1)
    assert project([item],'soft') == [0]
    after = float((item.energies(item.offset()).sum()/item.scale).sqrt())
    project([item],'hard')
    hard = float(item.offset().abs().max())
    assert err < 2e-5 and bn_err < 2e-5 and abs(after-RHO) < 2e-5 and hard < 2e-5
    return dict(conv_error=err,bn_error=bn_err,soft_ratio=after,hard_residual=hard,noop_equal=True)


def run(model, ref, layers, state, data, seed, old, new, arm):
    model.load_state_dict(state['model'])
    train = data.load(new,('train',))
    decisions = [data.load(d,('decision',)) for d in (old,new)]
    opt = torch.optim.Adam(model.parameters(), lr=2.5e-5)
    torch.set_rng_state(state['cpu'])
    torch.cuda.set_rng_state(state['cuda'])
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    curve = []
    for epoch in range(1,16):
        core.train_mode(model)
        start = now()
        active_steps = steps = 0
        hits = np.zeros(len(layers),dtype=int)
        for batch in data.batches(train,seed*10000+99+epoch):
            core.step(model,opt,batch)
            steps += 1
            if arm != 'adam':
                with previous.strict_fp32():
                    active = project(layers,arm)
                active_steps += bool(active)
                hits[active] += 1
        elapsed = now()-start
        old_acc,new_acc = [core.v.acc(model,data,pair) for pair in decisions]
        row = dict(old=old_acc,new=new_acc,steps=steps,active=active_steps,layers=hits.tolist(),train_s=elapsed)
        if epoch in (1,5,15):
            start = now()
            with previous.strict_fp32():
                row['audit'] = audit(ref,model,layers,data,decisions[0])
            row['audit_s'] = now()-start
            lim = {'hard':1e-4,'soft':RHO+1e-4}.get(arm)
            if lim and max(row['audit']['retained']) > lim:
                raise RuntimeError('audit budget exceeded')
        curve.append(row)
    result = dict(seed=seed,old=old,arm=arm,curve=curve,old_end=old_acc,new_end=new_acc,
                  auc=mean(e['new'] for e in curve),switch=state['curve'][-1])
    core.record(f'{seed}-{old}-{arm}.json', result)
    print('finished',seed,old,arm,round(old_acc,2),round(new_acc,2),flush=True)


def main():
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.hub.set_dir(str(core.BASE/'cache/hub'))
    with previous.strict_fp32():
        core.record('checks.json',checks())
    data = core.v.Images()
    for seed in range(316100,316103):
        for old,new in [('photo','sketch'),('sketch','photo')]:
            arms = [a for a in ('adam','hard','soft') if not (OUT/f'{seed}-{old}-{a}.json').exists()]
            if not arms:
                continue
            state = torch.load(previous.PRIOR/f'prefix-{seed}-{old}.pt',weights_only=False)
            model = core.make_model(seed)
            model.load_state_dict(state['model'])
            ref = copy.deepcopy(model).eval()
            start = now()
            with previous.strict_fp32():
                layers,info = write(model,data,data.load(old,('train',)))
            core.record(f'{seed}-{old}-write.json',dict(layers=info,seconds=now()-start))
            print('wrote',seed,old,len(layers),flush=True)
            for arm in arms:
                run(model,ref,layers,state,data,seed,old,new,arm)


if __name__ == '__main__':
    main()
