"""Exercise the unchanged PyTorch readout and the shifted risk on the exact example."""
import sys
from pathlib import Path
import torch
from torch.nn import functional as F
from exact import check,history,current,D,USED
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
from response_optimizer.readout import JointReadout
from response_optimizer.frame import carry
from cifar100_shift_v121.shifted import Moving


def expand(rows):
    count,y,x=zip(*rows)
    ids=torch.arange(len(rows)).repeat_interleave(torch.tensor(count))
    values=F.pad(torch.tensor(x,dtype=torch.float64),(0,D-USED))[ids]
    return values,torch.tensor(y)[ids],ids


def main():
    torch.set_num_threads(1)
    panels,res=check(quiet=True)
    src,labels,_=expand(current(panels[1,"A"]))
    identity=torch.eye(D,dtype=src.dtype)
    saved={}
    errors=[]
    for parity in (1,-1):
        h=JointReadout(D,100,"cpu")
        old,truth,_=expand(history(panels[parity,"A"]))
        h.observe(old,truth,10)
        assert (h(old).argmax(1)==truth).all()
        risk=Moving(h,src,labels)
        for endpoint in ("A","B"):
            rows=panels[parity,endpoint]
            ref=res[parity,endpoint]
            live,y,_=expand(current(rows))
            assert torch.equal(y,labels)
            head,delta=carry(h,src,live,y,True)
            head.observe(live,y,20)
            both,targets,index=expand(rows)
            scores=head(both)
            predicted=torch.tensor([[float(c) for c in row] for row in ref["scores"]],dtype=src.dtype)
            errors.append((scores-predicted[index]).abs().max().item())
            hits=scores.argmax(1)==targets
            assert [int(hits[mask].sum()) for mask in (targets<10,targets>=10)]==ref["hits"]
            loss,(rot,_,_,_)=risk.terms(F.normalize(live,dim=1),detail=True)
            errors.append((rot-identity).abs().max().item())
            errors.append(risk.describe(live)["length"])
            for z,k in zip(loss.tolist(),("old","current")):
                errors.append(abs(z-float(ref[k])))
            _,grad=risk.differentiate(live)
            if parity==1:
                saved[endpoint]=grad
            else:
                errors.extend((x-z).abs().max().item() for x,z in zip(grad,saved[endpoint]))
    assert all(e<1.e-9 for e in errors)
    print("All four exact predictions matched. Largest absolute discrepancy",max(errors))


if __name__=="__main__":
    main()
