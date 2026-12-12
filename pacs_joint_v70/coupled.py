"""Eliminate a joint, shared-label classifier correction at each body update."""
import torch
from response_optimizer.step import contrast
from response_optimizer.qp import box_minimum,gram


def penalty(x):
    return (x[:,:-1]-x[:,:-1].mean(0)).square().sum()/(x.shape[1]-1)


class Coupled:
    def __init__(self,rule):
        assert rule in ("joint","local","separate")
        self.rule = rule
        self.origin = None

    def prepare(self,x,w):
        if self.origin is None or self.rule=="local":
            self.origin = x
            self.w = contrast(w)
            g = x.T@x
            g.diagonal()[:-1].add_(penalty(x))
            self.ch = torch.linalg.cholesky(g)
        self.delta = contrast(w)
        self.map = self.transport(x)
        self.inherited = self.map@self.delta-self.w

    def fit(self,y):
        return torch.cholesky_solve(self.origin.T@y,self.ch)

    def transport(self,x):
        return torch.eye(x.shape[1],device=x.device,dtype=x.dtype)+self.fit(x-self.origin)

    def system(self,x,t,f):
        f_t = len(x)*f@t
        a = x.T@x+t.T@f_t
        a.diagonal()[:-1].add_(penalty(x))
        return torch.linalg.cholesky(a),f_t

    def __call__(self,rows,target,x,tri,history):
        # Column 0 is the free term. Other columns are subtracted times a.
        z = torch.cat([target[None],rows])
        l = torch.cat([-self.inherited[None],self.fit(rows)])
        factor,f_t = self.system(x,self.map,history)
        rhs = x.T@z
        if self.rule!="separate":
            rhs += f_t.T@l
        solved = torch.cholesky_solve(rhs,factor)
        H = gram(z,z)+len(x)*gram(l,history@l)-gram(rhs,solved)
        H = (H+H.T)/2
        assert torch.linalg.eigvalsh(H).min()>=-1.e-6
        q,g = H[1:,0],H[1:,1:]
        a,log = box_minimum(torch.diag(q).cpu().numpy(),g.cpu().numpy())
        bias = float(H[0,0]-q.sum())
        log["base"] += bias
        log["loss"] += bias
        log["inherited"] = float((self.inherited*(history@self.inherited)).sum().clamp_min(0.).sqrt())
        return a,log

    def amend(self,x,target,history,log):
        t = self.transport(x)
        offset = t@self.delta-self.w
        factor,f_t = self.system(x,t,history)
        rhs = x.T@target
        if self.rule!="separate":
            rhs -= f_t.T@offset
        step = torch.cholesky_solve(rhs,factor)
        h = t@step
        log["body_sq"] = float((offset*(history@offset)).sum())
        log["head_sq"] = float((h*(history@h)).sum())
        log["interaction"] = 2*float((h*(history@offset)).sum())
        log["joint_sq"] = float(((offset+h)*(history@(offset+h))).sum())
        return step
