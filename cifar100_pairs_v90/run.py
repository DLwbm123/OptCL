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
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwise import build as solve,predict,NAMES
from cifar100_conflicts_v85.audit import audit


def trial(seq,seed,arm="dual"):
    assert seq.split=="development"
    model = initialize(seed)
    history = JointReadout(512,100,"cuda")
    names = NAMES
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
        with strict():
            live = ctl.activate(log["s"],slow,lambda:panel()[0])
            base=carry(history,entry,live,labels,True)[0] if g else deepcopy(history)
            base.observe(live,labels,k)
            if g:
                history=carry(history,entry,slow,labels,True)[0]
            history.observe(slow,labels,k)
            begin=now()
            params,stats=solve(base)
            stats["solve_s"]=now()-begin
        elapsed=now()-t0
        assert all(torch.equal(p[:10*g],old[key]) for key,p in model.fc.state_dict().items())
        f,raw,y = seq.evaluate(model,g)
        matrices["raw"].append(score(raw,y))
        z=predict(f,base,params)
        counts={}
        for name,values in z.items():
            matrices[name].append(score(values,y))
            if g:
                r=audit(values.cpu().numpy(),y.cpu().numpy())
                counts[name]={k:v for k,v in r.items() if k!="pairs"}
        stats["counts"]=counts
        del z,params,f,y,base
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
