"""Paired development runs, joint ridge and shared-covariance heads on identical weights."""
import sys
import json
from copy import deepcopy
from pathlib import Path
import torch
root=Path.cwd().parent
sys.path[:0]=[str(root),str(Path(__file__).resolve().parent)]
from response_optimizer.cifar import (Images,Sequence,initialize,expand,capture,epoch,OUT,
                                      score,metrics,strict,record,now)
from response_optimizer.readout import JointReadout
from response_optimizer.frame import carry
from response_optimizer.portfolio import build
from response_optimizer.engine import numerical_bytes
from response_optimizer.temporal import DualStep
from metric import PairStep,geometry,F


def trial(seq,seed,arm,custom=None):
    assert seq.split=="development"
    model=initialize(seed)
    base=JointReadout(512,100,"cuda")
    matrices={k:[] for k in (("linear","within") if arm=="frozen" else ("linear","within","raw"))}
    stages=[]
    for g,ids in enumerate(seq.fit):
        torch.cuda.reset_peak_memory_stats()
        start=now()
        expand(model,10*g,seed)
        old={k:p[:g*10].clone() for k,p in model.fc.state_dict().items()}
        labels=seq.lut[seq.train.y[ids]]
        panel=lambda:capture(model,seq.train,ids)
        with strict():
            if custom is not None:
                ctl=custom(seq,model,panel,ids,base,arm)
            elif arm in ("pair","uniform","internal"):
                ctl=PairStep(model,panel,lambda:seq.train.batches(ids),base,arm)
            else:
                ctl=build(seq,arm,model,panel)
        entry=ctl.x.float() if hasattr(ctl,"x") else panel()[0]
        temporal=isinstance(ctl,DualStep)
        opt=None if arm=="frozen" else torch.optim.Adam(model.parameters(),lr=2.5e-5)
        checks=[]
        slow=None
        if opt is not None:
            for ep in range(15):
                epoch(model,opt,seq,g,seed,ep)
                if ctl is not None:
                    x,z=panel()
                    points=ctl.proposal(x) if ctl.fixed is None else None
                    with strict():
                        slow,log=ctl.commit(x,z,lambda:panel()[0],points)
                    checks.append(log)
                    del x,z,points
        if slow is None:
            slow=panel()[0] if opt else entry
        with strict():
            live=ctl.activate(log["s"],slow,lambda:panel()[0]) if temporal else slow
            livehead=carry(base,entry,live,labels,True)[0] if g else deepcopy(base)
            livehead.observe(live,labels,10*(g+1))
            if temporal:
                base=carry(base,entry,slow,labels,True)[0] if g else base
                base.observe(slow,labels,10*(g+1))
            else:
                base=livehead
            w,b,_=geometry(livehead)
        elapsed=now()-start
        assert all(torch.equal(p[:10*g],old[k]) for k,p in model.fc.state_dict().items())
        peak=torch.cuda.max_memory_allocated()
        state=numerical_bytes([ctl,opt,livehead,base,w,b],model)
        f,raw,y=seq.evaluate(model,g)
        matrices["linear"].append(score(F.normalize(f.double(),dim=1)@w+b,y))
        matrices["within"].append(score(livehead(f),y))
        if arm!="frozen":
            matrices["raw"].append(score(raw,y))
        if temporal:
            ctl.settle()
        del livehead,slow,live,entry,ctl,opt,f,raw,w,b
        stages.append(dict(train=elapsed,state=state,peak=peak,checks=checks))
        record(f"{seed}-{arm}.json",dict(arm=arm,seed=seed,order=seq.order,split=seq.split,
               classes=seq.classes.tolist(),stages=stages,matrices=matrices,
               endpoints={k:metrics(v) for k,v in matrices.items()}))
        print("progress",seed,arm,g+1,round(elapsed,2),flush=True)


def main(custom=None):
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    cfg=json.loads((OUT/"lock.json").read_text())
    assert cfg["frozen"]
    source=Images("train")
    for i,(order,seed) in enumerate(cfg["pairs"]):
        seq=Sequence(source,order)
        arms=cfg["arms"]
        for arm in arms[i:]+arms[:i]:
            p=OUT/f"{seed}-{arm}.json"
            if p.exists():
                r=json.loads(p.read_text())
                assert (r["split"],r["order"],r["arm"],r["seed"])==("development",order,arm,seed)
                if len(r["stages"])==10:
                    continue
            trial(seq,seed,arm,custom)


if __name__=="__main__":
    main()
