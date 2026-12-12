from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path.cwd().parent))
from response_optimizer.cifar import (Images,Sequence,initialize,expand,capture,now,
                                       strict,score,metrics,OUT,epoch,record)
from response_optimizer.blocks import BlockStep
from response_optimizer.readout import JointReadout
from cifar100_accounting_v45.run import finish
from exclude import Budget,commit,gram


def train(seq,arm):
    seed = 316100
    model = initialize(seed)
    head = JointReadout(512,100,"cuda")
    matrices, stages, archive = {},[],[]
    memory = None
    for g,ids in enumerate(seq.fit):
        t = now()
        expand(model,g*10,seed)
        old = {k:p[:10*g].clone() for k,p in model.fc.state_dict().items()}

        def panel():
            return capture(model,seq.train,ids)

        ctl = BlockStep(model,panel)
        budget = Budget(ctl,memory) if g and arm!="transfer" else None
        opt = torch.optim.Adam(model.parameters(),lr=2.5e-5)
        checks = []
        for ep in range(15):
            epoch(model,opt,seq,g,seed,ep)
            x,log = commit(ctl,panel,memory,arm,budget)
            checks.append(log)
        assert all(torch.equal(p[:10*g],old[k]) for k,p in model.fc.state_dict().items())
        del opt,ctl,budget
        head.observe(x,seq.lut[seq.train.y[ids]],10*(g+1))
        memory = (memory*g+gram(x))/(g+1) if g else gram(x)
        stages.append(dict(train=now()-t,checks=checks))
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
    for arm in ("both","decision","transfer"):
        if not (OUT/f"316100-{arm}.json").exists():
            train(seq,arm)
