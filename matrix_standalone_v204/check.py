"""CPU boundary and gradient-flow check, using generated inputs only."""
import json
from pathlib import Path
import torch
from torch import nn
from trial import Step,build


def check(kind,mode):
    torch.manual_seed(114)
    net=build(kind,114,"cpu")
    history=None
    records=[]
    for stage in (0,1):
        old=net.fc
        k=10*stage
        net.fc=nn.Linear(old.in_features,k+10)
        with torch.no_grad():
            for a,b in zip(net.fc.parameters(),old.parameters(),strict=True):
                a[:k].copy_(b[:k])
        op=Step(net,stage,dict(batches=36,rate=.1,target=.0002),mode,history)
        for _ in range(2):
            op.zero_grad()
            z=net(torch.randn(2,3,96,96))
            nn.functional.cross_entropy(z[:,k:],torch.tensor([1,4])).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            op.step()
        assert all(torch.equal(a[:k],b[:k]) for a,b in zip(net.fc.parameters(),old.parameters(),strict=True))
        history,stats=op.export()
        assert stats["violation"]<1.e-4 and stats["negative"]<1.e-4
        assert stats["matrices"]==(21 if kind=="cnn" else 52)
        records.append(dict(matrices=stats["matrices"],bytes=stats["state"]))
    assert records[0]==records[1]
    return dict(model=kind,mode=mode,stages=len(records),**records[0])


if __name__=="__main__":
    rows=[check(k,m) for k in ("cnn","transformer") for m in ("origin","drift")]
    Path("checks.json").write_text(json.dumps(rows,indent=2)+"\n")
    print(rows)
