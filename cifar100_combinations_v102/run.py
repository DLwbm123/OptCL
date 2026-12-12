"""Locked six-way comparison. Only timing, phase and completion are logged."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys
import json
import random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(Path.cwd().parent))
from state import Diagonal,Reservoir
from response_optimizer.cifar import (Images,Sequence,OUT,initialize,expand,capture,strict,now,
                                      metrics,score,record)
from response_optimizer.frame import carry
from response_optimizer.readout import JointReadout
from response_optimizer.temporal import DualStep
from response_optimizer.engine import numerical_bytes
from response_optimizer.evaluation import final_audit
from response_optimizer.upstream import load


def reference_factory():
    load(deterministic=True)
    # The same v16 factory is deployed under its neutral entry name on the training host.
    worker=sys.modules["worker"] if "worker" in sys.modules else sys.modules["job"]
    from adapter import Reference
    def build(cl,method,model,g,books):
        params=worker.get_fogo_config(has_reg=cl=="ewc",has_replay=cl=="der")
        proxy=SimpleNamespace(get_optimizer=worker.get_optimizer,get_fogo_config=lambda:params)
        return Reference(model,g,method,books,proxy,deterministic=method=="fogo")
    return build


def epoch(model,opt,seq,g,seed,ep,state):
    model.train()
    for layer in model.modules():
        if isinstance(layer,nn.modules.batchnorm._BatchNorm):
            layer.eval()
    k=g*10
    batches=0
    der=isinstance(state,Reservoir)
    for x,y in seq.train.batches(seq.fit[g],seed*10000+100*g+ep):
        opt.zero_grad()
        label=seq.lut[y]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits=model(x)
            loss=F.cross_entropy(logits[:,k:],label-k)
            if der and g:
                loss=loss+state.loss(model)
        if der:
            state.observe(x,label,logits)
        elif g:
            loss=loss+state.penalty(model)
        loss.backward()
        # Replay may update the features via historical scores. Old rows stay immutable.
        if k:
            for p in model.fc.parameters():
                p.grad[:k].zero_()
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        batches+=1
    assert batches==seq.steps


def trial(seq,seed,arm,build,cfg,path):
    cl,method=arm.split("-")
    random.seed(seed)
    np.random.seed(seed)
    model=initialize(seed)
    state=(Diagonal(**cfg["ewc"]) if cl=="ewc" else Reservoir(1000003*seq.order+seed,**cfg["der"]))
    books=None
    history=JointReadout(512,100,"cuda")
    dual=method=="dual"
    stages,matrices,audit=[],dict(raw=[],within=[]),{}
    for g,ids in enumerate(seq.fit):
        torch.cuda.reset_peak_memory_stats()
        start=now()
        k=10*g
        expand(model,k,seed)
        old={name:p[:k].clone() for name,p in model.fc.state_dict().items()}
        intact=lambda:all(torch.equal(p[:k],old[name]) for name,p in model.fc.state_dict().items())
        panel=lambda:capture(model,seq.train,ids)
        with strict():
            ctl=DualStep(model,panel,lambda:seq.train.batches(ids)) if dual else None
        begin=now()
        entry=ctl.x.float() if dual else panel()[0]
        extra=now()-begin if not dual else 0.
        opt=torch.optim.Adam(model.parameters(),lr=2.5e-5) if dual else build(cl,method,model,g,books)
        books=None
        checks=[]
        for ep in range(15):
            epoch(model,opt,seq,g,seed,ep,state)
            if dual:
                x,z=panel()
                points=ctl.proposal(x)
                with strict():
                    slow,log=ctl.commit(x,z,lambda:panel()[0],points)
                checks.append(log)
                del x,z,points
        if not dual:
            books=opt.end(expected_steps=15*seq.steps)
        del opt
        assert intact()
        if cl=="ewc" and g<9:
            # The next task starts from the committed weights, not the temporary deployment.
            with strict():
                state.consolidate(model,seq.train.batches(ids,seed*10000+g*100+88),seq.lut,k)
        if dual:
            with strict():
                active=ctl.activate(log["s"],slow,lambda:panel()[0])
            assert intact()
        core=now()-start-extra
        cache=state.stats()
        book_bytes=numerical_bytes(books,model)
        standby=(numerical_bytes([ctl.accepted,ctl.accepted_head],model)
                 if dual and hasattr(ctl,"accepted") else 0)
        raw_state=cache["memory"]+book_bytes+standby
        begin=now()
        with strict():
            if not dual:
                slow=active=panel()[0]
            labels=seq.lut[seq.train.y[ids]]
            pred=carry(history,entry,active,labels,True)[0] if g else deepcopy(history)
            pred.observe(active,labels,k+10)
            if dual and g:
                history=carry(history,entry,slow,labels,True)[0]
                history.observe(slow,labels,k+10)
            else:
                history=pred
            # For continuation the existing linear solution is not needed.
            # Only one deployed linear map is required at inference.
            coef,bias=pred.coef,pred.intercept
            history.coef=history.intercept=None
            del pred
        read_seconds=now()-begin+extra
        common=numerical_bytes([history,coef,bias],model)
        del entry,active,slow
        peak=torch.cuda.max_memory_allocated()
        begin=now()
        x,raw,y=seq.evaluate(model,g)
        logits=F.normalize(x.double(),dim=1)@coef+bias
        for name,z in (("raw",raw),("within",logits)):
            matrices[name].append(score(z,y))
            if g==9:
                audit[name]=final_audit(z,y,seq.classes)
        if dual:
            ctl.settle()
        assert intact()
        del x,raw,logits,z,coef,bias,ctl
        spent=now()-begin
        stages.append(dict(train=core+read_seconds,core=core,readout=read_seconds,evaluate=spent,
                           cl=cache,codebook=book_bytes,standby=standby,raw_bytes=raw_state,
                           readout_bytes=common,full_bytes=raw_state+common,peak=peak,checks=checks))
        endpoints={key:metrics(values) for key,values in matrices.items()}
        record(path.name,dict(arm=arm,order=seq.order,seed=seed,classes=seq.classes.tolist(),
               split=seq.split,train_per_task=len(ids),eval_per_task=len(seq.valid[g]),
               steps=seq.steps*15,stages=stages,matrices=matrices,endpoints=endpoints,audit=audit))
        print("progress",seq.order,seed,arm,g+1,round(core+read_seconds,2),flush=True)


def main():
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    cfg=json.loads((OUT/"lock.json").read_text())
    assert cfg["frozen"] and cfg["split"]=="official"
    build=reference_factory()
    train,test=Images("train"),Images("test")
    pairs=[(o,s) for o in cfg["orders"] for s in cfg["seeds"]]
    for i,(order,seed) in enumerate(pairs):
        seq=Sequence(train,order,test)
        assert seq.steps==40 and seq.split=="official"
        arms=cfg["arms"]
        for arm in arms[i:]+arms[:i]:
            path=OUT/f"{order}-{seed}-{arm}.json"
            if path.is_file():
                obj=json.loads(path.read_text())
                assert (order,seed,arm,seq.split)==(obj["order"],obj["seed"],obj["arm"],obj["split"])
                if len(obj["stages"])==10:
                    continue
            trial(seq,seed,arm,build,cfg,path)


if __name__=="__main__":
    main()
