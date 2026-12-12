"""Development data only. Moment updates never use held-out labels."""
from copy import deepcopy
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path.cwd().parent))
from response_optimizer.cifar import (Images,Sequence,initialize,expand,capture,
                                      epoch,score,metrics,strict,record,now)
from response_optimizer.readout import JointReadout
from response_optimizer.frame import carry
from response_optimizer.portfolio import build
from protect import constrained,diagnostic,append


def trial(seq,seed,arm="dual"):
    assert seq.split=="development"
    model = initialize(seed)
    history = JointReadout(512,100,"cuda")
    permanent = deepcopy(history)
    names = ("ordinary","protect","random","columns","bypass","permanent")
    matrices = {k:[] for k in (*names,"raw")}
    stages = []
    for g,ids in enumerate(seq.fit):
        t0 = now()
        expand(model,g*10,seed)
        old = {k:p[:10*g].clone() for k,p in model.fc.state_dict().items()}
        panel = lambda:capture(model,seq.train,ids)
        ctl = build(seq,arm,model,panel)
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
        entry = ctl.x.float()
        k = (g+1)*10
        readouts,stats = {},{}
        with strict():
            live = ctl.activate(log["s"],slow,lambda:panel()[0])
            if g:
                readouts["bypass"] = append(history,live,labels,k)
                for method in ("ordinary","protect","columns","random"):
                    readouts[method],stats[method] = constrained(history,entry,live,labels,k,method)
                readouts["permanent"],stats["permanent"] = constrained(permanent,entry,live,labels,k,"protect")
                permanent,stats["carry"] = constrained(permanent,entry,slow,labels,k,"protect")
                history = carry(history,entry,slow,labels,True)[0]
                history.observe(slow,labels,k)
            else:
                history.observe(slow,labels,k)
                permanent = deepcopy(history)
                readouts = {name:history for name in names}
        elapsed = now()-t0
        assert all(torch.equal(p[:10*g],old[key]) for key,p in model.fc.state_dict().items())
        f,raw,y = seq.evaluate(model,g)
        matrices["raw"].append(score(raw,y))
        for name,head in readouts.items():
            matrices[name].append(score(head(f),y))
        if g:
            stats["probe"] = diagnostic(f[-500:],y[-500:],readouts["bypass"],readouts["protect"])
        ctl.settle()
        del ctl,live,slow
        stages.append(dict(train=elapsed,checks=checks,stats=stats))
        results = dict(arm=arm,seed=seed,order=seq.order,split=seq.split,
                       stages=stages,matrices=matrices,endpoints={k:metrics(v) for k,v in matrices.items()})
        record(f"{seed}-{arm}.json",results)
        print("progress",seed,arm,g+1,round(elapsed,2),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    trial(Sequence(Images("train"),42),316100)
