from pathlib import Path
import sys

import torch

sys.path.insert(0,str(Path.cwd().parent))
from response_optimizer.cifar import (Images,Sequence,initialize,expand,capture,now,
                                       strict,score,metrics,OUT,record)
from response_optimizer.blocks import BlockStep
from response_optimizer.readout import JointReadout
from cifar100_accounting_v45.run import finish
from witness import Directions
from torch.nn import functional as F


def gradient_epoch(model,opt,seq,g,seed,ep,ctl):
    model.train()
    for layer in model.modules():
        if isinstance(layer,torch.nn.modules.batchnorm._BatchNorm):
            layer.eval()
    count = 0
    for x,y in seq.train.batches(seq.fit[g],seed*10000+g*100+ep):
        opt.zero_grad()
        ctl.target = seq.lut[y]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            out = model(x)
            loss = F.cross_entropy(out[:,g*10:],ctl.target-g*10)
        loss.backward()
        if g>0 and not count:
            assert all(torch.count_nonzero(p.grad[:g*10])==0 for p in model.fc.parameters())
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        count += 1
    assert count==seq.steps


def train(seq,arm):
    seed = 316100
    model = initialize(seed)
    head = JointReadout(512,100,"cuda")
    matrices, stages, archive = {},[],[]
    for g,ids in enumerate(seq.fit):
        t = now()
        expand(model,g*10,seed)
        old = {k:p[:10*g].clone() for k,p in model.fc.state_dict().items()}

        def panel():
            return capture(model,seq.train,ids)

        ctl = BlockStep(model,panel)
        opt = torch.optim.Adam(model.parameters(),lr=2.5e-5)
        sep = Directions(head,ctl.x,seq.lut[seq.train.y[ids]],g,arm)
        handle = model.fc.register_forward_pre_hook(sep.attach)
        diagnostics = []
        allocation = []
        for ep in range(15):
            sep.log = diagnostics
            gradient_epoch(model,opt,seq,g,seed,ep,sep)
            candidate,z = panel()
            points = ctl.proposal(candidate)
            with strict():
                x,log = ctl.commit(candidate,z,lambda:panel()[0],points)
            allocation.append(log["a"])
            del candidate,z,points
        handle.remove()
        assert sep.steps==540 and len(diagnostics)==15
        del sep
        assert all(torch.equal(p[:10*g],old[k]) for k,p in model.fc.state_dict().items())
        del opt,ctl
        head.observe(x,seq.lut[seq.train.y[ids]],10*(g+1))
        stages.append(dict(train=now()-t, checks=diagnostics, a=allocation))
        import math
        for item in diagnostics:
            for k,value in item.items():
                if isinstance(value,float):
                    assert math.isfinite(value), (g,k,value)
        f,raw,y = seq.evaluate(model,g)
        z = head(f)
        for key,out in dict(raw=raw,unit=z).items():
            matrices.setdefault(key,[]).append(score(out,y))
        if g<9:
            select = y//10==g
            archive.append((head.features(f[select]),raw[select],z[select],
                            head.coef.clone(),head.intercept.clone(),y[select]))
        print("progress",arm,g+1,round(stages[-1]["train"],2),flush=True)
        if arm=="unlocked":
            record("recovery.json",dict(stages=stages,matrices=matrices))
    with strict():
        shifts = finish(archive,head,f,raw,y,arm)
    endpoints = {k:metrics(mat) for k,mat in matrices.items()}
    record(f"{seed}-{arm}.json",dict(arm=arm,seed=seed,order=42,matrices=matrices,
                                     stages=stages,shifts=shifts,endpoints=endpoints))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    seq = Sequence(Images("train"),42)
    for arm in ("centered","uncentered","current","unlocked"):
        if not (OUT/f"316100-{arm}.json").exists():
            train(seq,arm)
