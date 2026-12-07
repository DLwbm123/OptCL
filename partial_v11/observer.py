"""Online observers. All admissions take effect after the current Adam update."""
import math

import torch


def span(sketch):
    u, s, _ = torch.linalg.svd(sketch, full_matrices=False)
    return u[:, s > max(1e-12, float(s[0])*1e-8)]


class Memory:
    def __init__(self, probe):
        self.probe = probe
        self.u = probe.new_empty((probe.size(0),0))
        self.anchor = None

    def protect(self, w):
        if self.anchor is not None:
            w -= ((w @ self.u-self.anchor) @ self.u.T)/1.1

    def admit(self, w, basis):
        value = w @ basis
        self.anchor = value if self.anchor is None else torch.cat((self.anchor,value),1)
        self.u = torch.cat((self.u,basis),1)

    def bytes(self):
        arrays = [v for v in vars(self).values() if torch.is_tensor(v)]
        scalars = sum(isinstance(v,(int,float)) for v in vars(self).values())
        return sum(t.numel()*t.element_size() for t in arrays)+8*scalars


class Whole(Memory):
    def __init__(self, probe):
        super().__init__(probe)
        self.probe = None
        self.sketch = torch.zeros_like(probe)
        self.previous = None
        self.fit = self.energy = self.total = 0.
        self.streak = 0

    def observe(self,t,x,e,y):
        if self.sketch is None:
            return
        self.sketch += x.T @ x[:,:2]
        if self.previous is not None:
            self.fit += float(e.square().sum()/(y.square().sum()+1e-12))
            self.energy += float((x @ self.previous).square().sum())
            self.total += float(x.square().sum())
        if t%16:
            return
        basis = span(self.sketch)
        valid = basis.size(1)==2
        stable = False
        if valid and self.previous is not None:
            cosine = torch.linalg.svdvals(self.previous.T @ basis)[-1]
            stable = float(cosine)**2 >= .99 and self.energy >= .000999*self.total
        self.streak = self.streak+1 if stable and self.fit/16 <= .01 else 0
        self.previous = basis if valid else None
        self.sketch.zero_()
        self.energy = self.total = self.fit = 0.
        if self.streak >= 2:
            self.sketch = self.previous = None
            return basis


class Partial(Memory):
    def __init__(self, probe, whiten):
        super().__init__(probe)
        self.whiten = whiten
        self.clear()

    def clear(self):
        self.sketch = torch.zeros_like(self.probe)
        self.basis = self.cov = self.coordinate = self.candidate = None
        self.mean = self.squares = self.energy = self.expected = 0.

    def observe(self,t,x,e,y):
        if self.u.size(1)==2:
            return
        k=(t-1)%12+1
        residual_x = x if not self.u.size(1) else x-(x @ self.u) @ self.u.T
        if k<=4:
            self.sketch += residual_x.T @ (residual_x @ self.probe)
            if k==4:
                self.basis=span(self.sketch)[:,:2-self.u.size(1)]
                r=self.basis.size(1)
                self.cov=x.new_zeros((r,r))
            return
        if not self.basis.size(1):
            if k==12:
                self.clear()
            return
        z=residual_x @ self.basis
        if k<=8:
            self.cov += z.T @ z/(4*len(z))
            if k==8:
                self.nominate(z,e)
            return
        if self.coordinate is not None:
            q=z @ self.coordinate
            # Batch order is randomly permuted upstream. Both halves use the same W.
            risk=self.validation_risk(z,e,q)
            self.mean += risk/4
            self.squares += risk*risk
            self.energy += float(q.square().mean())/4
        if k==12:
            se=math.sqrt(max(0.,self.squares-4*self.mean**2)/12)
            accepted = self.coordinate is not None and self.energy>=.5*self.expected and self.mean+2*se<=.0025
            basis=self.candidate if accepted else None
            self.clear()
            return basis

    def validation_risk(self,z,e,q):
        left,right=(e*q[:,None]).chunk(2)
        return float(left.mean(0) @ right.mean(0))/(2*e.size(1))

    def nomination_moment(self,z,e):
        return e.T @ z/len(z)

    def nominate(self,z,e):
        eig,v=torch.linalg.eigh(self.cov)
        supported=eig>max(1e-12,float(eig[-1])*1e-8)
        eig,v=eig[supported],v[:,supported]
        if not len(eig):
            return
        scale=eig.sqrt() if self.whiten else torch.ones_like(eig)
        coordinates=v/scale
        moment=self.nomination_moment(z,e) @ coordinates
        q=torch.linalg.svd(moment,full_matrices=False)[2][-1]
        self.coordinate=coordinates @ q
        self.expected=float(self.coordinate @ self.cov @ self.coordinate)
        physical=self.basis @ (v @ (scale*q))
        if self.u.size(1):
            physical -= self.u @ (self.u.T @ physical)
        self.candidate=torch.nn.functional.normalize(physical,dim=0)[:,None]
