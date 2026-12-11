"""Exact dense margin memory on six archived PACS prefixes."""
import importlib.util
import json
import random
import time
from contextlib import contextmanager
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from scipy.linalg import solve_triangular
from scipy.optimize import nnls
from torch.nn.utils import parameters_to_vector

OUT = Path.cwd()
PRIOR = OUT.parent / 'pacs_attribution_v17'
spec = importlib.util.spec_from_file_location('core', PRIOR / 'run.py')
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
LR = 2.5e-5
TOL = 1e-5


@contextmanager
def strict_fp32():
    cudnn, matmul = torch.backends.cudnn, torch.backends.cuda.matmul
    saved = cudnn.allow_tf32, matmul.allow_tf32
    cudnn.allow_tf32 = matmul.allow_tf32 = False
    try:
        yield
    finally:
        cudnn.allow_tf32, matmul.allow_tf32 = saved


def margins(logits, labels):
    target = labels[:, None]
    others = logits.scatter(1, target, -torch.inf)
    return (logits.gather(1, target).squeeze(1) - others.logsumexp(1))


class Memory:
    def __init__(self, model, data, old):
        model.eval()
        train = data.load(old, ('train',))
        params = [p for p in model.parameters() if p.requires_grad]
        self.sizes = [p.numel() for p in params]
        with strict_fp32(), torch.no_grad():
            scores = torch.cat([margins(model(x), y) for x, y in data.batches(train)])
            chosen = []
            for label in range(7):
                ids = torch.where((train[1] == label) & (scores > 0))[0]
                ids = ids[scores[ids].argsort(stable=True)]
                selected = [int(ids[int(q * (len(ids) - 1))]) for q in (.1, .3, .5, .7)]
                assert len(set(selected)) == 4, (label, len(ids))
                chosen.extend(selected)
            self.batch = next(data.batches(tuple(t[chosen] for t in train)))
        self.ids = chosen
        x, y = self.batch
        self.J = torch.empty((len(y), sum(self.sizes)), device='cuda', dtype=torch.float32)
        initial = []
        with strict_fp32():
            for i in range(len(y)):
                m = margins(model(x[i:i+1]), y[i:i+1])
                grads = torch.autograd.grad(m, params)
                self.J[i].copy_(torch.cat([g.reshape(-1) for g in grads]))
                initial.append(m.detach())
        self.initial = torch.cat(initial)
        assert (self.initial > 0).all()
        self.floor = self.initial / 2
        self.anchor_dot = self.dot(params)
        gram = torch.zeros(len(y), len(y), dtype=torch.float64, device='cuda')
        for part in self.J.split(65536, dim=1):
            block = part.double()
            gram.addmm_(block, block.T)
        g = gram.cpu().numpy()
        self.factor = np.linalg.cholesky(g)
        self.condition = float(np.linalg.cond(g))

    @torch.no_grad()
    def dot(self, params):
        with strict_fp32():
            return self.J @ parameters_to_vector(params)

    def predict(self, params):
        return self.initial + (self.dot(params) - self.anchor_dot)

    @torch.no_grad()
    def project(self, params):
        gap = self.floor - self.predict(params)
        before = gap.max().item()
        if before <= TOL:
            return False, max(0., before), max(0., before)
        rhs = solve_triangular(self.factor, gap.cpu().double().numpy(), lower=True)
        weights, _ = nnls(self.factor.T, rhs, maxiter=500)
        with strict_fp32():
            delta = self.J.T @ torch.as_tensor(weights, device='cuda', dtype=torch.float32)
        for p, update in zip(params, delta.split(self.sizes)):
            p.add_(update.view_as(p))
        after = (self.floor - self.predict(params)).clamp_min(0).max().item()
        if not np.isfinite(after) or after > .001:
            raise RuntimeError(f'post-projection violation {after} (before {before})')
        return True, before, after

    @torch.no_grad()
    def evaluate(self, model, params):
        model.eval()
        x, y = self.batch
        with strict_fp32():
            logits = model(x)
            real = margins(logits, y)
        return dict(predicted=self.predict(params).tolist(), real=real.tolist(),
                    correct=(logits.argmax(1) == y).tolist())


def run_arm(model, state, mem, data, old, new, seed, arm):
    model.load_state_dict(state['model'])
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=LR)
    train = data.load(new, ('train',))
    decision = [data.load(domain, ('decision',)) for domain in (old, new)]
    torch.set_rng_state(state['cpu'])
    torch.cuda.set_rng_state(state['cuda'])
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    curve = []
    torch.cuda.synchronize()
    start = time.monotonic()
    for epoch in range(15):
        core.train_mode(model)
        active = steps = 0
        max_pre = max_post = 0.
        for batch in data.batches(train, seed*10000+100+epoch):
            core.step(model, opt, batch)
            steps += 1
            if arm == 'margin':
                changed, pre, post = mem.project(params)
                active += changed
                max_pre, max_post = max(max_pre, pre), max(max_post, post)
        old_acc, new_acc = [core.v.acc(model, data, pair) for pair in decision]
        curve.append(dict(old=old_acc, new=new_acc, steps=steps, triggered=active,
                          max_pre=max_pre, max_post=max_post, probe=mem.evaluate(model, params)))
    torch.cuda.synchronize()
    row = dict(seed=seed, old=old, new=new, arm=arm, lr=LR, curve=curve,
               old_end=old_acc, new_end=new_acc, auc=mean(r['new'] for r in curve),
               switch_acc=state['curve'][-1], seconds=time.monotonic()-start)
    core.record(f'{seed}-{old}-{arm}.json', row)
    print('finished', seed, old, arm, old_acc, new_acc, flush=True)


def main():
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.hub.set_dir(str(core.BASE / 'cache/hub'))
    data = core.v.Images()
    for seed in range(316100, 316103):
        for old, new in [('photo', 'sketch'), ('sketch', 'photo')]:
            arms = [a for a in ('adam', 'margin') if not (OUT / f'{seed}-{old}-{a}.json').exists()]
            if not arms:
                continue
            checkpoint = PRIOR / f'prefix-{seed}-{old}.pt'
            state = torch.load(checkpoint, weights_only=False)
            model = core.make_model(seed)
            model.load_state_dict(state['model'])
            start = time.monotonic()
            mem = Memory(model, data, old)
            core.record(f'{seed}-{old}-write.json', dict(checkpoint=checkpoint.name, ids=mem.ids,
                        labels=mem.batch[1].tolist(), initial=mem.initial.tolist(), floor=mem.floor.tolist(),
                        condition=mem.condition, shape=list(mem.J.shape), dense_bytes=mem.J.nbytes,
                        seconds=time.monotonic()-start))
            for arm in arms:
                run_arm(model, state, mem, data, old, new, seed, arm)
            del mem, model, state
    print('completed six pairs', flush=True)


if __name__ == '__main__':
    main()
