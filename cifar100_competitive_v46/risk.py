"""Current and reverse class competition via implicit ridge derivatives."""
import torch
from torch.nn import functional as F


def feature(x):
    f = F.normalize(x.double(),dim=1)
    return torch.cat((f,f.new_ones((len(f),1))),dim=1)


class Competition:
    def __init__(self, head, y, x0, width=10):
        self.y = F.one_hot(y,int(head.active)+width).double()
        self.d = head.gram.size(0)
        self.k = int(head.active)
        self.history = head.gram.new_empty((self.d+1, self.d+1))
        h = self.history
        h[:-1,:-1] = head.gram
        h[:-1,-1] = h[-1,:-1] = head.rhs.sum(1)
        h[-1,-1] = head.counts.sum()
        self.rhs = torch.cat((head.rhs,head.counts[None,:]),0)[:,:self.k+width]
        self.x = feature(x0)
        self.w, self.factor, self.mu = self.fit(self.x)
        self.base = self.energy(self.x,self.w)

    def fit(self, x):
        normal = self.history+x.T@x
        n = normal[-1,-1]
        mu = normal[:-1,-1]/n
        reg = (normal[:-1,:-1].trace()-n*mu.square().sum())/self.d
        normal.diagonal()[:-1].add_(reg)
        tri = torch.linalg.cholesky(normal)
        w = torch.cholesky_solve(self.rhs+x.T@self.y,tri)
        return w, tri, mu

    def energy(self,x,w):
        old = (w[:,self.k:]*(self.history@w[:,self.k:])).sum()
        new = (x@w[:,:self.k]).square().sum()
        return torch.stack([old,new])

    def predict(self, points):
        design = [feature(h) for h in points]
        v = torch.stack([r-l for l,r in zip(design,design[1:])])
        shift = v@self.w
        residual = self.y-self.x@self.w
        rhs = v.transpose(1,2)@residual - self.x.T@shift
        dreg = 2*((self.x[:,:-1]-self.mu)*v[:,:,:-1]).sum((1,2))/self.d
        rhs[:,:-1] -= dreg[:,None,None]*self.w[:-1]
        deriv = torch.cholesky_solve(rhs,self.factor.expand(len(v),-1,-1))
        col = torch.cat([self.w[None,:,self.k:],deriv[:,:,self.k:]],dim=0)
        row = torch.cat([(self.x@self.w)[None,:,:self.k],(shift+self.x@deriv)[:,:,:self.k]],dim=0)
        qold = col.flatten(1)@(self.history@col).flatten(1).T
        qnew = row.flatten(1)@row.flatten(1).T
        q = qold+qnew
        self.q = torch.stack([qold,qnew])
        centered = q/q[0,0]
        return centered[1:,1:].cpu().numpy(),-centered[0,1:].cpu().numpy()

    def actual(self, x):
        u = feature(x)
        return self.energy(u,self.fit(u)[0])

    def log(self, a, x):
        p = self.x.new_tensor([1.]+a.tolist())
        pred = (self.q@p)@p
        actual = self.actual(x)
        return dict(initial=self.base.tolist(), predicted=pred.tolist(), observed=actual.tolist())
