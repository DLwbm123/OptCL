"""Scalar response allocation from an active panel and historical moments."""
import torch


def center(z):
    return z - z.mean(-1, keepdim=True)


def historical_rows(weight):
    return (weight.view(-1, 10, weight.size(1)) -
            weight.view(-1, 10, weight.size(1)).mean(1, keepdim=True)).flatten(0,1)


class Moments:
    def __init__(self):
        self.n = 0

    def add(self, x):
        x = x.double()
        n0 = self.n
        self.n += len(x)
        if n0 == 0:
            self.mean = x.mean(0)
            self.second = (x.T @ x) / len(x)
        else:
            self.mean = (self.mean*n0+x.sum(0))/self.n
            self.second = (self.second*n0+x.T @ x)/self.n

    def energy(self, w, b):
        return ((w * (self.second @ w)).sum() + 2*b.dot(self.mean @ w) + b.square().sum())


class Controller:
    def __init__(self, x0):
        self.origin = x0
        self.mean = x0.double().mean(0)
        self.x = x0.double()-self.mean
        gram = self.x.T @ self.x
        self.penalty = gram.trace()/len(gram)
        gram.diagonal().add_(self.penalty)
        self.tri = torch.linalg.cholesky(gram)

    def decompose(self, value):
        d = value.double()
        y = d.mean(0)
        residual = d-y
        w = torch.cholesky_solve(self.x.T @ residual, self.tri)
        b = y-self.mean @ w
        r = (residual-self.x@w).square().sum() + self.penalty*w.square().sum()
        return w, b, r

    def measure(self, proposed, fc, history):
        delta = proposed-self.origin
        cur = center(delta @ fc[-10:].T)
        e = cur.double().square().sum()
        r = self.decompose(cur)[2]
        diag = {"base": e, "unexplained": r}
        if len(fc)>10:
            older = historical_rows(fc[:-10])
            groups = len(older)//10
            past = delta @ older.T
            w, b, u = self.decompose(past)
            local = past.double().square().sum()/groups
            isotropic = delta.double().square().sum()*older.double().square().sum()/(groups*delta.size(1))
            # Ridge residuals are not orthogonal to fitted values. The cross term
            # is twice the penalty, one copy of which is already included in u.
            support = (u+self.penalty*w.square().sum()+len(proposed)*history.energy(w,b))/groups
            diag.update(local=local, support=support, isotropic=isotropic)
        return diag

    def decide(self, proposed, fc, history, mode):
        diag = self.measure(proposed, fc, history)
        a = diag["unexplained"]/(diag["base"]+diag.get(mode, 0.)).clamp_min(1.e-14)
        diag["fraction"] = a
        report = dict(zip(diag, torch.stack(list(diag.values())).tolist()))
        assert -1e-6 <= report["fraction"] <= 1.000001
        return min(1., max(0., report["fraction"])), report
