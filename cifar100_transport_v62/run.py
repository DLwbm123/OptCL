"""Paired diagnostic of time horizons. Every variant shares every long-term step."""
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path.cwd().parent))
from response_optimizer.cifar import (Sequence,Images,initialize,expand,capture,epoch,metrics,
                                      score,strict,record,now)
from response_optimizer.temporal import DualStep
from response_optimizer.readout import JointReadout

from copy import deepcopy
from transport import carry

RULES = ("stable","dual")


def trial():
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    seq = Sequence(Images("train"),42)
    seed = 316100
    model = initialize(seed)
    head = JointReadout(512,100,"cuda")
    histories = {k:deepcopy(head) for k in ("within","whole")}
    matrices = {name:{"unit":[],"raw":[],"within":[],"whole":[]} for name in RULES}
    matrices["dual"]["local"] = []
    stages = []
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
        completed = {}
        entry = ctl.x.float()
        for arm in RULES:
            s = log["s"] if arm=="dual" else 0.
            with strict():
                current = ctl.deploy(s,head,labels,slow,lambda:panel()[0])
                x = panel()[0] if s else slow
                predictors = dict(unit=current)
                for k,h in histories.items():
                    if g:
                        pred,err = carry(h,entry,x,labels,k=="within")
                        log[arm+"_"+k] = err
                    else:
                        pred = deepcopy(h)
                    pred.observe(x,labels,10*(g+1))
                    predictors[k] = pred
                    if arm=="stable":
                        completed[k] = pred
                if arm=="dual":
                    if g:
                        pred,err = carry(head,slow,x,labels,True)
                        log["local"] = err
                    else:
                        pred = deepcopy(head)
                    pred.observe(x,labels,10*(g+1))
                    predictors["local"] = pred
            assert all(torch.equal(p[:10*g],old[k]) for k,p in model.fc.state_dict().items())
            f,raw,y = seq.evaluate(model,g)
            m = matrices[arm]
            m["raw"].append(score(raw,y))
            for key,p in predictors.items():
                m[key].append(score(p(f),y))
            endpoints = {k:metrics(mat) for k,mat in m.items()}
            ctl.settle()
            record(f"{seed}-{arm}.json",dict(arm=arm,seed=seed,order=42,matrices=m,
                                             stages=stages,endpoints=endpoints))
        histories = completed
        head.observe(slow,labels,10*(g+1))
        del ctl,slow
        print("progress",g+1,round(stages[-1]["train"],2),flush=True)


if __name__=="__main__":
    trial()
