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
from pending import finish,angle,before,summarize,F
from response_optimizer.engine import numerical_bytes


class Probe:
    """Old development images remain private to this evaluator."""
    def __init__(self):
        self.previous=None
        self.last=None

    @torch.no_grad()
    def track(self,model,seq,g):
        self.previous=self.last
        f,_,_=seq.evaluate(model,g)
        self.last=F.normalize(f.double(),dim=1)

    def measure(self,choices):
        y=self.last[:len(self.previous)]
        def error(x):
            return float((x-y).square().sum(1).mean())
        return dict(identity=error(self.previous),**{name:error(self.previous@q) for name,q in choices.items()})


def trial(seq,seed,arm="dual"):
    assert seq.split=="development"
    model = initialize(seed)
    names=("lag","center","ordinary","whole")
    histories={name:JointReadout(512,100,"cuda") for name in names}
    probe=Probe()
    matrices = {k:[] for k in (*names,"raw")}
    stages = []
    for g,ids in enumerate(seq.fit):
        t0 = now()
        expand(model,g*10,seed)
        old = {k:p[:10*g].clone() for k,p in model.fc.state_dict().items()}
        panel = lambda:capture(model,seq.train,ids)
        ctl = build(seq,arm,model,panel)
        labels = seq.lut[seq.train.y[ids]]
        entry=ctl.x.float()
        choices={}
        stats={}
        with strict():
            if g>=2:
                begin=now()
                fresh=before(snapshot,seq.train.batches(ids))
                choices["lag"]=angle(fresh,entry,labels,False)
                choices["center"]=angle(fresh,entry,labels,True)
                choices.update(previous_maps)
                stats.update(extra_s=now()-begin,lag_bytes=numerical_bytes([snapshot,pending],model))
                del snapshot,fresh
            if g:
                histories={n:finish(h,pending,choices.get(n)) for n,h in histories.items()}
                assert all(int(h.active)==g*10 for h in histories.values())
                del pending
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
        k = (g+1)*10
        with strict():
            live = ctl.activate(log["s"],slow,lambda:panel()[0])
            current={}
            for n,h in histories.items():
                base=carry(h,entry,live,labels,True)[0] if g else deepcopy(h)
                base.observe(live,labels,k)
                current[n]=base
            if g<9:
                pending=summarize(slow,labels)
                if g:
                    previous_maps={n:angle(entry,slow,labels,n=="ordinary") for n in ("ordinary","whole")}
                    snapshot=ctl.origin
        elapsed=now()-t0
        assert all(torch.equal(p[:10*g],old[key]) for key,p in model.fc.state_dict().items())
        f,raw,y = seq.evaluate(model,g)
        matrices["raw"].append(score(raw,y))
        for n,head in current.items():
            matrices[n].append(score(head(f),y))
        if g>=2:
            stats["probe"]=probe.measure(choices)
        ctl.settle()
        if g<9:
            probe.track(model,seq,g)
        del current,choices,f,entry,y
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
