from pathlib import Path
import sys
import json
import torch
sys.path.insert(0,str(Path.cwd().parent))

from response_optimizer.cifar import (OUT,Sequence,Images,initialize,expand,capture,epoch,
                                      metrics,score,strict,record,now)
from response_optimizer.blocks import BlockStep
from response_optimizer.qp import allocate
from response_optimizer.step import transfer,contrast
from response_optimizer.readout import JointReadout
from press import measure


@torch.no_grad()
def final(ctl,panel,readout,labels,arm):
    model = ctl.model
    proposed = [p.detach().clone() for p,_,_ in ctl.anchor]
    candidate,z = panel()
    points = ctl.proposal(candidate)
    with strict():
        a,_,log = allocate(points,model.fc.weight,ctl,"memory")
        entry = measure(ctl.x,labels%10,None)
        path = []
        best = None
        for j in range(9):
            s = j/8
            adjusted = a+s*(1.-a)
            for q,(p,p0,i) in zip(proposed,ctl.anchor):
                p.copy_(q).lerp_(p0,1.-float(adjusted[i]))
            x,_ = panel()
            r = measure(x,labels,readout)
            path.append(r)
            gap = (r["correct"]-entry["correct"] if arm=="entry" else
                   r["correct"]-2*r["within"]+len(x) if arm=="parity" else -abs(j-2))
            value = (min(0,gap),-j)
            if best is None or value>best[0]:
                best = (value,j,adjusted,x)
        _,j,a_final,x = best
        for q,(p,p0,i) in zip(proposed,ctl.anchor):
            p.copy_(q).lerp_(p0,1.-float(a_final[i]))
        w,b = transfer(x,contrast(z[:,-10:]))
        model.fc.weight[-10:].copy_(w)
        model.fc.bias[-10:].copy_(b)
        log.update(entry=entry,path=path,s=j/8,applied=a_final.tolist())
        return x,log


def train(seq,arm):
    seed = 316100
    model = initialize(seed)
    head = JointReadout(512,100,"cuda")
    matrices,stages = {},[]
    for g,ids in enumerate(seq.fit):
        t = now()
        expand(model,10*g,seed)
        old = {k:p[:10*g].clone() for k,p in model.fc.state_dict().items()}

        def panel():
            return capture(model,seq.train,ids)

        ctl = BlockStep(model,panel)
        ytrain = seq.lut[seq.train.y[ids]]
        opt = torch.optim.Adam(model.parameters(),lr=2.5e-5)
        checks = []
        for ep in range(15):
            epoch(model,opt,seq,g,seed,ep)
            if g and ep==14:
                x,log = final(ctl,panel,head,ytrain,arm)
            else:
                candidate,z = panel()
                points = ctl.proposal(candidate)
                with strict():
                    x,log = ctl.commit(candidate,z,lambda:panel()[0],points)
                del candidate,z,points
            checks.append(log)
        assert all(torch.equal(p[:10*g],old[k]) for k,p in model.fc.state_dict().items())
        del opt,ctl
        head.observe(x,ytrain,10*(g+1))
        stages.append(dict(train=now()-t,checks=checks))
        f,raw,y = seq.evaluate(model,g)
        for key,out in dict(raw=raw,unit=head(f)).items():
            matrices.setdefault(key,[]).append(score(out,y))
        endpoints = {k:metrics(mat) for k,mat in matrices.items()}
        record(f"{seed}-{arm}.json",dict(arm=arm,seed=seed,order=42,matrices=matrices,
                                         stages=stages,endpoints=endpoints))
        print("progress",arm,g+1,round(stages[-1]["train"],2),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    seq = Sequence(Images("train"),42)
    for arm in ("entry","parity","fixed"):
        path = OUT/f"316100-{arm}.json"
        if not path.exists() or len(json.loads(path.read_text())["stages"])<10:
            train(seq,arm)
