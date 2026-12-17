"""Exercise the public optimizer in five tiny models with an in-task resume."""
import copy
import json
import sys
from pathlib import Path
import torch
import torch.nn.functional as F
from optimizer import MatrixOptimizer,Rule

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"matrix_gradient_profile_v203"))
from matrix_gradient_profile_v203.compatibility import build,batch


def backward(model,opt,task,x,y):
    opt.zero_grad()
    z=model(x)
    if task=="regression":
        loss=F.mse_loss(z,y)
    elif task=="causal_lm":
        loss=F.cross_entropy(z.flatten(0,1),y.flatten())
    else:
        loss=F.cross_entropy(z,y)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)


def exercise(task):
    torch.manual_seed(1901)
    net=build(task).double()
    params=list(net.parameters())
    fixed=[(p,p.detach().clone()) for p in params if not p.requires_grad]
    matrices=[p for p in params if p.requires_grad and p.ndim>1]
    opt=MatrixOptimizer(params)
    resumed=None
    changed=turned=nonzero=0
    error=0.
    for stage in range(2):
        for step in range(4):
            x,y=batch(task,stage)
            if torch.is_floating_point(x):
                x=x.double()
            if torch.is_floating_point(y):
                y=y.double()
            backward(net,opt,task,x,y)
            before=[]
            if stage:
                with torch.no_grad():
                    for p in matrices:
                        w=p.reshape(1,p.size(0),-1)
                        z,_=Rule(w,"full",4).update(w,p.grad.reshape_as(w),.1,.1,.0002)
                        before.append((p.detach().clone(),(z-w).flatten()))
            opt.step()
            assert all(torch.isfinite(p).all() for p in params)
            if resumed is not None:
                backward(alt,resumed,task,x,y)
                resumed.step()
                error=max([error]+[float((p.detach()-q.detach()).abs().max()) for p,q in
                                   zip(params,alt.parameters(),strict=True)])
            if stage:
                for p,(start,delta) in zip(matrices,before,strict=True):
                    actual=(p.detach()-start).flatten()
                    changed+=int((actual-delta).abs().max()>1.e-7)
                    if delta.norm()>1.e-12 and actual.norm()>1.e-12:
                        nonzero+=1
                        c=float(delta@actual/(delta.norm()*actual.norm()))
                        turned+=int(c<1.-1.e-6)
            if stage==1 and step==1:
                alt=copy.deepcopy(net)
                resumed=MatrixOptimizer(alt.parameters())
                resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
        opt.finish_task()
        assert all(torch.equal(p,q) and p not in opt.state for p,q in fixed)
        assert all(opt.state[p]["profile"].numel()==2*(p.size(0)+p[0].numel()) for p in matrices)
    assert changed>0 and error<1.e-8
    return dict(task=task,steps=8,matrices=len(matrices),frozen=len(fixed),
                bytes=sum(opt.state[p]["profile"].nbytes for p in matrices),
                comparisons=4*len(matrices),different=changed,nonzero=nonzero,turned=turned,
                resume_error=error)


if __name__=="__main__":
    torch.set_num_threads(1)
    rows=[exercise(task) for task in ("regression","segmentation","patch_classification","causal_lm","low_rank")]
    (here/"compatibility.json").write_text(json.dumps(rows,indent=2)+"\n")
    print(rows)
