"""Numerical equivalence for all parameter shapes and an in-memory reload."""
import io
import torch
from matrix_marginal_v372.optimizer import MarginalAdam
from matrix_balanced_v375.response_adam import ResponseAdam
from matrix_probe_v364.optimizer import gram_error


def nested(a,b,values):
    if isinstance(a,torch.Tensor):
        assert a.shape==b.shape and a.dtype==b.dtype and a.device==b.device
        values.append((a-b).abs().max().to(device="cuda",dtype=torch.float64))
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            nested(a[k],b[k],values)
    elif isinstance(a,(list,tuple)):
        for x,y in zip(a,b,strict=True):
            nested(x,y,values)
    else:
        assert a==b


def audit(net,pool,gradient,lr):
    torch.cuda.reset_peak_memory_stats()
    ps=list(net.parameters())
    original=MarginalAdam(ps,lr=lr,mode="identity",diagnostics=True)
    def make(xs):
        dest=[torch.nn.Parameter(v.detach().clone())for v in xs]
        return dest,ResponseAdam(dest,lr=lr)
    ports=[make(ps)]
    worst=ps[0].new_zeros(2)
    checks=[]
    for i in range(1,121):
        gradient(net,pool[(i-1)%len(pool)])
        original.step()
        for j,(params,opt) in enumerate(ports):
            for q,p in zip(params,ps,strict=True):
                q.grad=p.grad
            opt.step()
            with torch.no_grad():
                err=torch.stack([v.abs().max()for v in torch._foreach_sub(params,ps)]).max()
                worst[j]=torch.maximum(worst[j],err)
        if i==57:
            params,opt=ports[0]
            st=next(t for t in opt.state.values() if "basis"in t)
            assert "rows"in st and "pending"in st and st["basis"].abs().max()>0
            with io.BytesIO() as stream:
                torch.save(([v.detach()for v in params],opt.state_dict()),stream)
                stream.seek(0)
                loaded,state=torch.load(stream,weights_only=True)
                params2,opt2=make(loaded)
                opt2.load_state_dict(state)
                ports.append((params2,opt2))
                del loaded,state
    orig=original.report()
    assert orig["change_sq"]>0 and orig["active"]>0
    for pars,opt in ports:
        assert opt.param_groups[0]["tick"]==original.param_groups[0]["tick"]==120
        values=[]
        for a,b in zip(ps,pars,strict=True):
            nested(original.state[a],opt.state[b],values)
        checks.append(dict(tensors=len(values),maximum=torch.stack(values).max().item()))
    g=max(gram_error(opt)for _,opt in ports)
    assert g<.001 and max(t["maximum"] for t in checks)==0
    assert worst.max().item()==0
    return dict(steps=120,restart=57,after=63,parameters=sum(p.numel()for p in ps),tensors=len(ps),
                parameter_error=worst.tolist(),state=checks,gram=g,corrections=int(orig["changed"]),
                movement=orig["change_sq"],peak=torch.cuda.max_memory_allocated())
