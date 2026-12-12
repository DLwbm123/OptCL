"""Paired development. Shadow rows are scored without mutating the dual model."""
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
from response_optimizer.engine import numerical_bytes
from response_optimizer.temporal import DualStep
from cifar100_geometry_v94.metric import geometry,F
from update import factory,Anchored


def trial(seq,seed,arm,custom):
    assert seq.split=="development"
    model=initialize(seed)
    base=JointReadout(512,100,"cuda")
    matrices={k:[] for k in (("linear","within") if arm=="frozen" else ("linear","within","raw"))}
    stages=[]
    auxiliary={}
    for g,ids in enumerate(seq.fit):
        torch.cuda.reset_peak_memory_stats()
        start=now()
        expand(model,10*g,seed)
        old={k:p[:g*10].clone() for k,p in model.fc.state_dict().items()}
        labels=seq.lut[seq.train.y[ids]]
        panel=lambda:capture(model,seq.train,ids)
        with strict():
            ctl=custom(seq,model,panel,ids,base,arm)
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
        if isinstance(ctl,Anchored):
            # Match the bfloat16 forward of the actual final linear layer, also for the shadow.
            h=ctl.exposed
            with torch.autocast("cuda",dtype=torch.bfloat16):
                weight=h["w"].T.contiguous()
                projected=torch.cat([F.linear(x,weight,h["b"]).float()
                                     for part in f.chunk(g+1) for x in part.split(128)])
                del weight
            if arm=="dual":
                auxiliary.setdefault("shadow",[]).append(score(projected,y))
            else:
                # Quantify any rounding mismatch without replacing the original prediction.
                checks[-1]["batch_mismatch"]=int((raw.argmax(1)!=projected.argmax(1)).sum())
                projected=raw
            groups=projected.reshape(len(f),-1,10)
            stripped=groups-groups.mean(2,keepdim=True)
            auxiliary.setdefault("centered",[]).append(score(stripped.flatten(1),y))
            del h,projected,groups,stripped
        if temporal:
            ctl.settle()
        del livehead,slow,live,entry,ctl,opt,f,raw,w,b
        stages.append(dict(train=elapsed,state=state,peak=peak,checks=checks))
        record(f"{seed}-{arm}.json",dict(arm=arm,seed=seed,order=seq.order,split=seq.split,
               classes=seq.classes.tolist(),stages=stages,matrices=matrices,auxiliary=auxiliary,
               endpoints={k:metrics(v) for k,v in matrices.items()}))
        print("progress",seed,arm,g+1,round(elapsed,2),flush=True)


def main():
    custom=factory()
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
