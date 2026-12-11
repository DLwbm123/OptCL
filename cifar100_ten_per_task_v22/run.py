"""Ten classes per task; pair the first two, then extend the forward Adam stream."""
import importlib.util
from pathlib import Path
import torch

OUT = Path.cwd()
spec = importlib.util.spec_from_file_location('base',OUT.parent/'cifar100_two_task_v21/run.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
core = base.core


@torch.no_grad()
def score(model,data,group,seen):
    model.eval()
    allowed = torch.zeros(100, dtype=torch.bool, device='cuda')
    allowed[torch.cat([data.groups[i] for i in seen])] = True
    within = torch.zeros_like(allowed)
    within[data.groups[group]] = True
    counts = torch.zeros(4, dtype=torch.long, device='cuda')
    for x,y in data.batches(data.decision[group]):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits = model(x)
        pred = logits.masked_fill(~allowed,-torch.inf).argmax(1)
        local = logits.masked_fill(~within,-torch.inf).argmax(1)
        counts += torch.stack(((pred==y).sum(), (local==y).sum(), (~within[pred]).sum(),
                               (logits.argmax(1)==y).sum()))
    n = len(data.decision[group])
    a,b,c,d = counts.tolist()
    assert n == 500 and d<=a<=b and a+c<=n
    return dict(seen=100*a/n,task=100*b/n,cross=100*c/n,all100=100*d/n,n=n)


def frozen(model,path):
    core.budget(50_000_000)
    tmp = path.with_suffix('.part')
    torch.save(model.state_dict(),tmp)
    tmp.replace(path)


def pair(data,old):
    new = 1-old
    arms = [a for a in ('adam','hard','soft') if not (OUT/f'{old}-{a}.json').exists()]
    if not arms:
        return
    model = base.model_init()
    state = base.prefix(model,data,old)
    switch = score(model,data,old,[old,new])
    first = score(model,data,old,[old])
    with base.spectral.previous.strict_fp32():
        layers,info = base.spectral.write(model,data,data.train[old])
    core.record(f'write-{old}.json',dict(layers=info))
    for arm in arms:
        model.load_state_dict(state['model'])
        torch.set_rng_state(state['cpu'])
        torch.cuda.set_rng_state(state['cuda'])
        opt = torch.optim.Adam(model.parameters(),lr=base.LR)
        curve = []
        for ep in range(15):
            row = base.train_epoch(model,opt,data,new,1,ep,layers,arm)
            row.update(old=score(model,data,old,[old,new]),new=score(model,data,new,[old,new]))
            curve.append(row)
        if old==0 and arm=='adam':
            frozen(model,OUT/'stage2.pt')
        core.record(f'{old}-{arm}.json',dict(switch=first,fixed20=switch,curve=curve))
        print('pair',old,arm,first['seen'],row['old']['seen'],row['new']['seen'], flush=True)


def main():
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    data = base.Images(tasks=10)
    for old in (0,1):
        pair(data,old)
    model = base.model_init()
    model.load_state_dict(torch.load(OUT/'stage2.pt',weights_only=True))
    trajectory = []
    for group in range(2,10):
        opt = torch.optim.Adam(model.parameters(),lr=base.LR)
        for ep in range(15):
            base.train_epoch(model,opt,data,group,group,ep)
        row = [score(model,data,i,range(group+1)) for i in range(group+1)]
        trajectory.append(row)
        core.record('continuation.json',trajectory)
        print('stage',group+1,round(sum(v['seen'] for v in row)/len(row),2),flush=True)


if __name__=='__main__':
    main()
