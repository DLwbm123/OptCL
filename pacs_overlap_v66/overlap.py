import torch
from response_optimizer.qp import box_minimum,gram


def allocate(rows,target,x,tri,history,*,weighted):
    residual = target-x@torch.cholesky_solve(x.T@target,tri)
    linear = (rows*residual).sum((1,2))
    g = gram(rows,rows)
    models = torch.cholesky_solve(x.T@rows,tri)
    penalty = len(x)*gram(models,history@models)
    penalty = (penalty+penalty.T)/2
    # n B' F B is bounded by B' A B <= D' D as quadratic forms.
    assert torch.linalg.eigvalsh(penalty).min()>=-1.e-6
    assert torch.linalg.eigvalsh(g-penalty).min()>=-1.e-6
    a,log = box_minimum(torch.diag(linear).cpu().numpy(),(g+penalty if weighted else g).cpu().numpy())
    add = float((target*residual).sum()-linear.sum())
    log["base"] += add
    log["loss"] += add
    v = torch.as_tensor(a,device=x.device)
    log["overlap"] = float((v@penalty@v).clamp_min(0.)/(v@g@v).clamp_min(1.e-10))
    return a,log
