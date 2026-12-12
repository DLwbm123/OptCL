"""Paired diagnostic of time horizons. Every variant shares every long-term step."""
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path.cwd().parent))
from response_optimizer.cifar import (Sequence,Images,initialize,expand,capture,epoch,metrics,
                                      score,strict,record,now)
from response_optimizer.temporal import DualStep
from response_optimizer.readout import JointReadout

RULES = dict(stable=0.,quarter=.25,half=.5,full=1.,dual=None)


def trial():
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    seq = Sequence(Images("train"),42)
    seed = 316100
    model = initialize(seed)
    head = JointReadout(512,100,"cuda")
    matrices,stages = {name:{"unit":[],"raw":[]} for name in RULES},[]
    for g,ids in enumerate(seq.fit):
        t0 = now()
        expand(model,10*g,seed)
        old = {k:p[:10*g].clone() for k,p in model.fc.state_dict().items()}
        panel = lambda:capture(model,seq.train,ids)
        ctl = DualStep(model,panel,lambda:seq.train.batches(ids))
        labels = seq.lut[seq.train.y[ids]]
        opt = torch.optim.Adam(model.parameters(),lr=2.5e-5)
        checks = []
        for ep in range(15):
            epoch(model,opt,seq,g,seed,ep)
            x,z = panel()
            points = ctl.proposal(x)
            with strict():
                slow,log = ctl.commit(x,z,lambda:panel()[0],points)
            checks.append(log)
            del x,z,points
        del opt
        stages.append(dict(train=now()-t0,checks=checks))
        for arm,fixed in RULES.items():
            s = (log["s"] if fixed is None else fixed) if g else 0.
            with strict():
                current = ctl.deploy(s,head,labels,slow,lambda:panel()[0])
            assert all(torch.equal(p[:10*g],old[k]) for k,p in model.fc.state_dict().items())
            f,raw,y = seq.evaluate(model,g)
            m = matrices[arm]
            for key,out in dict(unit=current(f),raw=raw).items():
                m[key].append(score(out,y))
            endpoints = {k:metrics(mat) for k,mat in m.items()}
            ctl.settle()
            del current,f,raw,y,out
            record(f"{seed}-{arm}.json",dict(arm=arm,seed=seed,order=42,matrices=m,
                                             stages=stages,endpoints=endpoints))
        head.observe(slow,labels,10*(g+1))
        del ctl,slow
        print("progress",g+1,round(stages[-1]["train"],2),flush=True)


if __name__=="__main__":
    trial()
