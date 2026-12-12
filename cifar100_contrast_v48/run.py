from pathlib import Path
import sys

import torch
from contrast import Separator

sys.path.insert(0,str(Path.cwd().parent))
from response_optimizer.cifar import (Images,Sequence,initialize,expand,capture,now,
                                       strict,score,metrics,OUT,epoch,record)
from response_optimizer.blocks import BlockStep
from response_optimizer.readout import JointReadout
from cifar100_accounting_v45.run import finish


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
        if g:
            sep = Separator(head,ctl.x,g,arm)
            handle = model.fc.register_forward_pre_hook(sep.attach)
        diagnostics = []
        allocation = []
        for ep in range(15):
            if g:
                sep.check = diagnostics
            epoch(model,opt,seq,g,seed,ep)
            candidate,z = panel()
            points = ctl.proposal(candidate)
            with strict():
                x,log = ctl.commit(candidate,z,lambda:panel()[0],points)
            allocation.append(log["a"])
            del candidate,z,points
        shift = None
        if g:
            handle.remove()
            assert sep.steps==540 and len(diagnostics)==15
            shift = [sep.before,sep.end(x)]
            del sep
        assert all(torch.equal(p[:10*g],old[k]) for k,p in model.fc.state_dict().items())
        del opt,ctl
        head.observe(x,seq.lut[seq.train.y[ids]],10*(g+1))
        stages.append(dict(train=now()-t, checks=diagnostics, separation=shift, a=allocation))
        f,raw,y = seq.evaluate(model,g)
        z = head(f)
        for key,out in dict(raw=raw,unit=z).items():
            matrices.setdefault(key,[]).append(score(out,y))
        if g<9:
            select = y//10==g
            archive.append((head.features(f[select]),raw[select],z[select],
                            head.coef.clone(),head.intercept.clone(),y[select]))
        print("progress",arm,g+1,round(stages[-1]["train"],2),flush=True)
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
    for arm in ("null","free","random"):
        if not (OUT/f"316100-{arm}.json").exists():
            train(seq,arm)
