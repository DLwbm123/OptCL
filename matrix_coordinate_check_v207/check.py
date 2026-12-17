"""Tiny two-class streams under function-preserving changes of coordinates."""
from pathlib import Path
import json
import sys
import torch
import torch.nn.functional as F

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"matrix_entry_axis_v205"))
from direction import MatrixOptimizer as Direction
from native import MatrixOptimizer as Drift

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
cfg=json.loads((here/"plan.json").read_text())


def stream(mode,key):
    eye=torch.eye(2)
    p=eye.flip(0) if key=="swap" else eye
    q=torch.diag(torch.tensor([1.,-1.])) if key=="sign" else p
    x=q@torch.ones(2)/2**.5
    w=torch.nn.Parameter(torch.zeros(2,2))
    cls=Drift if mode=="drift" else Direction
    opt=cls([w],mode,cfg["batches"],lr=cfg["base"],rms=cfg["target"])
    records=[]
    for t,labels in enumerate(cfg["labels"]):
        for y in labels:
            target=p[:,y].argmax().reshape(1)
            opt.zero_grad()
            loss=F.cross_entropy((w@x).reshape(1,-1),target)
            loss.backward()
            before=w.detach().clone()
            opt.step()
            records.append(((p.T@w.detach()@q),float((w.detach()-before).norm()),
                            float((p.T@w.detach()@x).softmax(0)[0])))
        opt.finish_task()
        if t==0:
            axis=q.T@opt.state[w]["profile"].flatten()
    return records,axis


def check():
    summary={}
    for mode in cfg["rules"]:
        ref,h=stream(mode,"identity")
        table={}
        for key in cfg["tests"]:
            alt,q=stream(mode,key)
            rows=[]
            for i,((w,step,p),(v,length,r)) in enumerate(zip(ref,alt,strict=True)):
                error=float((w-v).norm())
                if i<2 or key!="sign":
                    assert error<1.e-11 and abs(p-r)<1.e-11
                rows.append(dict(step=i+1,step_length=length,parameter_error=error,
                                 class0_probability=r,probability_gap=r-p))
            table[key]=dict(history_alignment=abs(float(h@q/(h.norm()*q.norm()))),rows=rows)
        summary[mode]=table
    return summary


if __name__=="__main__":
    s=check()
    Path("checks.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n")
    for k,d in s.items():
        print(k,d["sign"]["history_alignment"],[round(z["parameter_error"],8) for z in d["sign"]["rows"]])
