"""Run from the new directory with the v16 checkout available (see start.sh)."""
from pathlib import Path
import copy
import json
import os
import random
import shutil
import sys
from statistics import mean
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

OUT = Path.cwd()
BASE = Path(os.environ['BASE']).resolve()
sys.path.insert(0, str(BASE))
os.chdir(BASE)
# The deployed v16 worker was named job.py.
if (BASE / 'worker.py').exists():
    import worker as v
else:
    import job as v

def budget(estimate=2_000_000):
    size = sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())
    if size + estimate > 2_000_000_000 or shutil.disk_usage(OUT).free < estimate + 100_000_000:
        raise RuntimeError('output budget or disk space')

def record(name, obj):
    budget()
    v.save(OUT / name, obj)

def train_mode(model):
    model.train()
    for layer in model.modules():
        if isinstance(layer, nn.modules.batchnorm._BatchNorm):
            layer.eval()

def step(model, opt, batch, memory=None, bf16=True):
    x, y = batch
    opt.zero_grad()
    if memory:
        memory.begin()
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bf16):
        loss = F.cross_entropy(model(x), y)
    if memory:
        memory.end_forward()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()

def make_model(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = v.get_resnet18_PACS(pretrained=True).cuda()
    weights = torch.load(BASE/'cache/hub/checkpoints/resnet18-f37072fd.pth', map_location='cpu', weights_only=True)
    for name, buf in model.backbone.named_buffers():
        if name in weights:
            buf.copy_(weights[name])
    return model

def equivalence(model, batch):
    # Compare branch logic without nondeterministic CUDA reductions.
    torch.use_deterministic_algorithms(True)
    checks = {}
    for bf16 in (False, True):
        left, right = copy.deepcopy(model), copy.deepcopy(model)
        train_mode(left)
        train_mode(right)
        empty = v.FunctionalMemory(right)
        opts = [v.get_optimizer(m, SimpleNamespace(optimizer=a, lr=5e-5)) for m,a in [(left,'adam'),(right,'optcl')]]
        initial_rng = torch.cuda.get_rng_state()
        step(left, opts[0], batch, bf16=bf16)
        torch.cuda.set_rng_state(initial_rng)
        step(right, opts[1], batch, empty, bf16)
        # Disabled correction after Adam.step().
        diff = max((a-b).abs().max().item() for a,b in zip(left.parameters(),right.parameters()))
        checks['bf16' if bf16 else 'fp32'] = diff
        assert diff == 0, checks
    torch.use_deterministic_algorithms(False)
    record('equivalence.json', checks)

def prefix(path, seed, old, data):
    model = make_model(seed)
    train, decision = data.load(old, ('train',)), data.load(old, ('decision',))
    if not (OUT/'equivalence.json').exists():
        equivalence(model, next(data.batches(train, seed*10000)))
        model = make_model(seed)
    mem = v.FunctionalMemory(model)
    opt = torch.optim.Adam(model.parameters(), lr=5e-5)
    writes, curve = [], []
    for epoch in range(15):
        train_mode(model)
        for batch in data.batches(train, seed*10000+epoch):
            before = [b.admitted for b in mem.banks]
            step(model, opt, batch, mem)
            mem.project()
            for i,b in enumerate(mem.banks):
                if b.admitted > before[i]:
                    writes.append([mem.step, i, b.admitted])
        curve.append(v.acc(model, data, decision))
        print(path.stem, 'prefix epoch', epoch+1, flush=True)
    banks = [(b.basis,b.targets,b.radii) for b in mem.banks]
    state = dict(model=model.state_dict(), banks=banks, curve=curve, writes=writes,
                 steps=mem.step, cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(),
                 python=random.getstate(), numpy=np.random.get_state())
    budget(55_000_000)
    tmp = path.with_suffix('.part')
    torch.save(state, tmp)
    tmp.replace(path)
    record(path.stem+'.json', dict(curve=curve,writes=writes,steps=mem.step))

def diag_batch(data, pair):
    x,y=pair
    ids=torch.cat([torch.where(y==c)[0][:4] for c in y.unique()])
    return next(data.batches((x[ids],y[ids])))

@torch.no_grad()
def features(model, batch):
    # Collect the exact input to the classifier on the evaluation-only examples.
    linear = next(m for m in model.head.modules() if isinstance(m,nn.Linear))
    captured=[]
    hook=linear.register_forward_pre_hook(lambda m,args: captured.append(args[0].detach()))
    try:
        model.eval()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=model(batch[0])
        return captured[0].float(), F.cross_entropy(logits.float(),batch[1]).item()
    finally:
        hook.remove()

def conv_probe(model, bank, batch):
    module=bank.module
    captured={}
    def hook(m,args,out):
        captured['x']=args[0].detach()
        out.register_hook(lambda grad: captured.update(grad=grad.detach()))
    handle=module.register_forward_hook(hook)
    try:
        model.eval()
        with torch.autocast('cuda',enabled=False):
            loss=F.cross_entropy(model(batch[0]),batch[1])
        grad=torch.autograd.grad(loss,module.weight)[0].flatten(1)
    finally:
        handle.remove()
    x,g=captured['x'].float(),captured['grad'].float()
    q=torch.stack(bank.basis,1)
    z=torch.einsum('bihw,ir->brhw',x,q)
    exact=torch.einsum('bohw,brhw->or',g,z[:,:,::module.stride[0],::module.stride[1]])
    approx=g.sum((2,3)).T@z.mean((2,3))
    truth=grad@q
    error=lambda a: ((a-truth).norm()/truth.norm().clamp_min(1e-12)).item()
    return dict(exact_rel=error(exact),pooled_rel=error(approx),
                pooled_cos=F.cosine_similarity(approx,truth,dim=0).tolist())

@torch.no_grad()
def residuals(mem):
    return [((b.weight@torch.stack(b.basis,1)-torch.stack(b.targets,1)).norm(dim=0)-
             torch.stack(b.radii)).clamp_min(0).tolist() for b in mem.banks]

@torch.no_grad()
def correct(mem, mode):
    if mode=='off':
        return
    if mode in ('on','self'):
        mem.project()
        return
    for b in mem.banks:
        q=torch.stack(b.basis,1)
        r=b.weight@q-torch.stack(b.targets,1)
        scale=(1-torch.stack(b.radii)/r.norm(dim=0).clamp_min(1e-8)).clamp_min(0)
        b.weight.sub_((r*scale)@q.T)

def suffix(path, seed, domains, lr, mode, data, audit=None):
    state=torch.load(path,weights_only=False)
    model=make_model(seed)
    model.load_state_dict(state['model'])
    mem=v.FunctionalMemory(model)
    for bank,(basis,targets,radii) in zip(mem.banks,state['banks']):
        assert len(basis)>0
        bank.basis,bank.radii=basis,radii
        bank.targets=[(bank.weight.detach()@q).clone() for q in basis] if mode.startswith('self') else targets
    opt=torch.optim.Adam(model.parameters(),lr=lr)
    old,new=domains
    train=data.load(new,('train',))
    decisions=[data.load(d,('decision',)) for d in domains]
    diag=diag_batch(data,decisions[0])
    head=mem.banks[-1].module
    w0,b0=head.weight.detach().clone(),head.bias.detach().clone()
    h0,_=features(model,diag)
    if audit is not None:
        audit.start(model, mem, diag)
    name=f'{seed}-{old}-{lr:g}-{mode}'
    conv=[]
    if lr==5e-5 and mode=='off':
        # One shared real train batch. FP32 autograd is the reference for spatial pooling.
        batch=next(data.batches(train,seed*10000+100))
        conv=[conv_probe(model,b,batch) for b in mem.banks[:-1]]
        assert max(c['exact_rel'] for c in conv)<.01,conv
    torch.set_rng_state(state['cpu'])
    torch.cuda.set_rng_state(state['cuda'])
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    params=list(model.parameters())
    curve,diagnostics=[],[]
    n=0
    for epoch in range(15):
        train_mode(model)
        batches=(len(train[1])+31)//32
        for j,batch in enumerate(data.batches(train,seed*10000+100+epoch)):
            n+=1
            sample=n in (1,10,50) or j+1==batches
            if sample:
                prior=[p.detach().clone() for p in params]
            step(model,opt,batch)
            if sample:
                candidate=[p.detach().clone() for p in params]
                _,raw_loss=features(model,diag)
                pre=residuals(mem)
                if audit is not None and n == 1:
                    audit.snapshot("adam", model, mem, diag)
            with torch.no_grad():
                correct(mem,mode)
                if audit is not None:
                    audit.projected(n, model, mem, diag)
                if sample:
                    _,after_loss=features(model,diag)
                    delta=[c-a for c,a in zip(candidate,prior)]
                    raw_norm=torch.stack([d.norm().square() for d in delta]).sum().sqrt()
                    applied=torch.stack([(p-a).norm().square() for p,a in zip(params,prior)]).sum().sqrt()
                    correction=torch.stack([(p-c).norm().square() for p,c in zip(params,candidate)]).sum().sqrt()
                    post=residuals(mem)
                    scale=applied/raw_norm.clamp_min(1e-12)
                    saved=[p.clone() for p in params]
                    for p,a,d in zip(params,prior,delta):
                        p.copy_(a+scale*d)
                    _,matched_loss=features(model,diag)
                    for p,s in zip(params,saved):
                        p.copy_(s)
                    diagnostics.append(dict(step=n,raw_ce=raw_loss,protected_ce=after_loss,
                        matched_ce=matched_loss,raw_norm=raw_norm.item(),applied_norm=applied.item(),
                        correction_ratio=(correction/raw_norm.clamp_min(1e-12)).item(),before=pre,after=post))
                    train_mode(model)
        acc=[v.acc(model,data,pair) for pair in decisions]
        h,_=features(model,diag)
        with torch.no_grad():
            combos=[100*(F.linear(feat,w,b).argmax(1)==diag[1]).float().mean().item()
                    for feat,w,b in [(h0,w0,b0),(h0,head.weight,head.bias),(h,w0,b0),(h,head.weight,head.bias)]]
        curve.append(dict(old=acc[0],new=acc[1],head_feature_acc=combos))
    old_end=curve[-1]['old']
    result=dict(seed=seed,old=old,lr=lr,mode=mode,curve=curve,diagnostics=diagnostics,conv=conv,
                switch_acc=state['curve'][-1],old_end=old_end,new_end=curve[-1]['new'],
                switch_drop=state['curve'][-1]-old_end,auc=mean(r['new'] for r in curve),
                af=max(state['curve']+[r['old'] for r in curve])-old_end)
    record(name+'.json',result)
    print('completed',name,old_end,flush=True)
    return result

def paired(rows,lr,mode):
    pairs=[]
    for row in rows:
        if row['mode']!=mode or row['lr']!=lr: continue
        off=next(r for r in rows if r['seed']==row['seed'] and r['old']==row['old'] and r['lr']==lr and r['mode']=='off')
        pairs.append(dict(seed=row['seed'],old=row['old'],**{k:row[k]-off[k] for k in ('old_end','new_end','auc')}))
    assert len(pairs)==6
    means={k:mean(r[k] for r in pairs) for k in ('old_end','new_end','auc')}
    orders={d:mean(r['old_end'] for r in pairs if r['old']==d) for d in ('photo','sketch')}
    passed=means['old_end']>=2 and min(orders.values())>0 and min(means['new_end'],means['auc'])>=-1
    return dict(lr=lr,mode=mode,pairs=pairs,means=means,order_old=orders,passed=passed)

def main():
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    torch.hub.set_dir(str(BASE/'cache/hub'))
    data=v.Images()
    rows=[]
    def run_group(configs):
        for seed in range(316100,316103):
            for domains in [('photo','sketch'),('sketch','photo')]:
                path=OUT/f'prefix-{seed}-{domains[0]}.pt'
                if not path.exists():
                    prefix(path,seed,domains[0],data)
                for lr,mode in configs:
                    output=OUT/f'{seed}-{domains[0]}-{lr:g}-{mode}.json'
                    if output.exists():
                        rows.append(json.loads(output.read_text()))
                    else:
                        rows.append(suffix(path,seed,domains,lr,mode,data))
    rates=(2.5e-5,5e-5)
    run_group([(lr,m) for lr in rates for m in ('off','on')])
    result=[paired(rows,lr,'on') for lr in rates]
    record('first_stage.json',result)
    if not any(r['passed'] for r in result):
        modes=('self','strong','self_strong')
        run_group([(5e-5,m) for m in modes])
        result.extend(paired(rows,5e-5,m) for m in modes)
    record('summary.json',result)

if __name__=='__main__':
    main()
