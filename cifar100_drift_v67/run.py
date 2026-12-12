"""Isolated probes of old feature motion along one development trajectory."""
from copy import deepcopy
from pathlib import Path
import sys
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path.cwd().parent))
from response_optimizer.cifar import (Sequence,Images,initialize,expand,capture,epoch,
                                      score,strict,record,now)
from response_optimizer.temporal import DualStep
from response_optimizer.readout import JointReadout

from response_optimizer.frame import carry,rotation


def trial():
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    seq = Sequence(Images("train"),42)
    seed = 316100
    model = initialize(seed)
    head = JointReadout(512,100,"cuda")
    histories = {k:deepcopy(head) for k in ("within","whole")}
    matrices = {k:[] for k in ("unit","raw","within","whole")}
    estimates = {k:None for k in ("unit","within","whole")}
    records = []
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
        elapsed = now()-t0
        entry = ctl.x.float()
        committed = {}
        current = {}
        predicted = {}
        long_maps = {}
        with strict():
            active = ctl.activate(log["s"],slow,lambda:panel()[0])
            for k,base in histories.items():
                if g:
                    pred,_ = carry(base,entry,active,labels,k=="within")
                    keep,_ = carry(base,entry,slow,labels,k=="within")
                    predicted[k] = estimates[k]@rotation(entry,active,labels,k=="within")[0]
                    long_maps[k] = rotation(entry,slow,labels,k=="within")[0]
                else:
                    keep,pred = deepcopy(base),deepcopy(base)
                pred.observe(active,labels,10*(g+1))
                keep.observe(slow,labels,10*(g+1))
                current[k],committed[k] = pred,keep
            current["unit"] = deepcopy(head)
            current["unit"].observe(active,labels,10*(g+1))
            head.observe(slow,labels,10*(g+1))
        histories = committed
        assert all(torch.equal(p[:10*g],old[k]) for k,p in model.fc.state_dict().items())
        # Only this audit branch can see the dev features, all training state
        # transitions above are fixed, and this code has no optimizer reference.
        f,raw,y = seq.evaluate(model,g)
        matrices["raw"].append(score(raw,y))
        for k,readout in current.items():
            matrices[k].append(score(readout(f),y))
        if g:
            predicted["unit"] = estimates["unit"]
            truth = F.normalize(f[:g*500].double(),dim=1)
            for k,z in predicted.items():
                records.extend(audit(g,k,current["within"],z,truth))
        ctl.settle()
        dev = F.normalize(capture(model,seq.evalset,seq.valid[g])[0].double(),dim=1)
        for k,x in estimates.items():
            if g:
                x = x@long_maps[k] if k in long_maps else x
                estimates[k] = torch.cat((x,dev))
            else:
                estimates[k] = dev
        del ctl,slow,active
        record("diagnostic.json",dict(seed=seed,order=42,matrices=matrices,records=records))
        print("progress",g+1,round(elapsed,2),flush=True)


@torch.no_grad()
def audit(g,key,common,estimated,truth):
    pred,actual = common(estimated),common(truth)
    err = pred-actual
    err -= err.mean(1,keepdim=True)
    winners = pred.argmax(1)==actual.argmax(1)
    top = pred.topk(2,dim=1).values
    sufficient = (top[:,0]-top[:,1])>2.*err.abs().amax(1)
    assert not (sufficient & ~winners).any()
    outcomes = dict(feature=(estimated-truth).square().sum(1),score=err.square().sum(1),
                    same=winners.double(),certified=sufficient.double())
    values = {k:v.reshape(g,500).mean(1).tolist() for k,v in outcomes.items()}
    return [dict(time=g+1,source=i+1,rule=key,**{k:v[i] for k,v in values.items()}) for i in range(g)]


if __name__=="__main__":
    trial()
