"""Coupled minimax response of dense or rank-limited maps in small coordinates.

The input metrics, ranks and task-start maps stay fixed during a proposal.
All arrays in the optimization below are double precision. No autodiff required.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class Moment:
    floor: float
    rows: np.ndarray  # (directions, input dimension)

    def __post_init__(self):
        if (not np.isfinite(self.floor) or self.floor <= 0 or
                self.rows.ndim != 2 or not np.isfinite(self.rows).all()):
            raise ValueError("nonpositive or invalid input metric")

    def plus(self, other):
        return Moment(self.floor+other.floor, np.vstack((self.rows, other.rows)))

    def energy(self, change):
        return self.floor*np.square(change).sum()+np.square(change@self.rows.T).sum()

    @property
    def nbytes(self):
        return self.rows.nbytes+8


def summarize(means, mean_square_norm, width=8):
    """Sum of uncentered dominant modes of the pooled panel plus isotropic remainder."""
    n,d = means.shape
    if not n or not d or width < 1 or mean_square_norm <= 0:
        raise ValueError("expected a positive-energy training panel")
    means = np.asarray(means,dtype=np.float64)/np.sqrt(n)
    _,s,vt = np.linalg.svd(means, full_matrices=False)
    keep = min(width,len(s))
    low = s[:keep,None]*vt[:keep]
    remainder = max(mean_square_norm*1e-6,mean_square_norm-np.square(low).sum())
    return Moment(remainder/d,low)


class Basis:
    """Joint congruence without ever forming an input-dimension dense inverse."""
    def __init__(self,old,new):
        if old.rows.shape[1]!=new.rows.shape[1]:
            raise ValueError("different input dimensions")
        v = np.linalg.qr(np.vstack((old.rows,new.rows)).T,mode="reduced")[0]
        eye = np.eye(v.shape[1])
        def restricted(moment):
            x = moment.rows@v
            return x.T@x+moment.floor*eye
        h,c = restricted(old),restricted(new)
        root = np.linalg.cholesky(h+c)
        y = np.linalg.solve(root,h)
        y = np.linalg.solve(root,y.T)
        w,q = np.linalg.eigh((y+y.T)/2.)
        if not np.all((0.<w)&(w<1.)):
            raise ArithmeticError("singular pencil")
        # If R=root@q then H=R diag(w) R^T on the active space.
        r = root@q
        self.axes = v
        self.forward = v@r
        self.back = np.linalg.solve(r,v.T)
        self.h = np.r_[w, old.floor]
        self.c = np.r_[1.-w, new.floor]

    def reduce(self,x):
        return x@self.forward, x-(x@self.axes)@self.axes.T

    def curve(self,delta):
        z,t = self.reduce(delta)
        return np.r_[np.square(z).sum(0),np.square(t).sum()]

    def apply(self,x,weights):
        # The isotropic tail needs only one scalar, even when d is large.
        return x*weights[-1]+((x@self.forward)*(weights[:-1]-weights[-1]))@self.back


def rank_coordinates(basis,left0,right0,left1,right1):
    """Union of both column spaces, with the isotropic tail compressed by QR."""
    left = np.linalg.qr(np.hstack((left0,left1)),mode="reduced")[0]
    q0,q1 = (left.T@left0)@right0,(left.T@left1)@right1
    u,v = basis.reduce(np.vstack((q0,q1)))
    z = np.hstack((u,np.linalg.qr(v.T,mode="r").T))
    y0,yp = np.split(z,2)
    tail = z.shape[1]-u.shape[1]
    h,c = [np.r_[row[:-1],np.repeat(row[-1],tail)] for row in (basis.h,basis.c)]
    return (h,c,y0,yp),left,(q0,q1)


def align(left,right):
    u,_,vt = np.linalg.svd(left.swapaxes(1,2)@right,full_matrices=False)
    return right@(u@vt).swapaxes(1,2)


@dataclass
class Point:
    price: float
    mixing: np.ndarray
    old: float
    new: float
    dual: float
    frame: object = None
    bridge: bool = False

    @property
    def value(self):
        return max(self.old,self.new)

    @property
    def gap(self):
        return self.value-self.dual


class Frontier:
    """One shared price across a stack of maps; rows may be zero-padded."""
    def __init__(self,h,c,energy,targets=None,rank=None):
        h,c,energy = [np.asarray(a,np.float64) for a in (h,c,energy)]
        if h.shape != c.shape or h.shape!=energy.shape or h.ndim!=2:
            raise ValueError("inconsistent axes")
        a,b = h*energy,c*energy
        old,new = a.sum(1,keepdims=True),b.sum(1,keepdims=True)
        if not np.all((old>0.)&(new>0.)) or not np.all((h>0.)&(c>0.)&(energy>=0)):
            raise ValueError("nonpositive proposal energy or input metric")
        self.h,self.c = h/old,c/new
        self.u,self.v = a/old,b/new
        self.rank = rank
        if rank is not None:
            self.y0,self.yp = targets
            if (self.y0.shape!=self.yp.shape or self.y0.shape[::2]!=h.shape
                    or not 0<rank<self.y0.shape[1]):
                raise ValueError("rank or target dimension mismatch")
            self.delta = self.yp-self.y0

    @classmethod
    def low_rank(cls,blocks,rank):
        h,c,x,y = [np.stack(col) for col in zip(*blocks)]
        return cls(h,c,np.square(y-x).sum(1),(x,y),rank)

    def evaluate(self,price,frame=None,relax=False):
        if not 0.<=price<=1.:
            raise ValueError("price outside [0,1]")
        wh,wc = price*self.h,(1.-price)*self.c
        weights = wh+wc
        mix = wc/weights
        old = (self.u*np.square(mix)).sum(1)
        new = (self.v*np.square(1.-mix)).sum(1)
        lower = price*old+(1.-price)*new
        if self.rank is None or relax:
            return Point(price,mix,float(old.mean()),float(new.mean()),float(lower.mean()))
        free = self.y0+self.delta*mix[:,None,:]
        covariance = (free*weights[:,None,:])@free.swapaxes(1,2)
        _,vec = np.linalg.eigh(covariance)
        best = vec[:,:,-self.rank:]
        residual = free-best@(best.swapaxes(1,2)@free)
        lower += (np.square(residual)*weights[:,None,:]).sum((1,2))
        if frame is None:
            frame = best
        value = frame@(frame.swapaxes(1,2)@free)
        old = (np.square(value-self.y0)*self.h[:,None,:]).sum((1,2))
        new = (np.square(value-self.yp)*self.c[:,None,:]).sum((1,2))
        return Point(price,mix,float(old.mean()),float(new.mean()),float(lower.mean()),frame)

    def solve(self,relax=False,tol=2e-8):
        # Old leakage minus new approximation error is a supergradient.
        a,b = 0.,1.
        lo,hi = None,None
        for _ in range(38):
            p = self.evaluate((a+b)/2.,relax=relax)
            if p.gap <= tol:
                return p
            if p.old>p.new:
                a,lo = p.price,p
            else:
                b,hi = p.price,p
        if relax or self.rank is None or lo is None or hi is None:
            return p
        # A tie at the rank cutoff can have no balanced eigenbasis returned by eigh.
        # Interpolate the limiting subspaces; always certify the actual primal gap.
        price = (a+b)/2.
        origin,dest = lo.frame,align(lo.frame,hi.frame)
        s,t = 0.,1.
        best = min((lo,hi),key=lambda x:x.gap)
        for _ in range(42):
            w = (s+t)/2.
            frame = np.linalg.qr((1.-w)*origin+w*dest,mode="reduced")[0]
            candidate = self.evaluate(price,frame=frame)
            candidate.bridge = True
            if candidate.gap < best.gap:
                best = candidate
            if best.gap <= tol:
                break
            if candidate.old > candidate.new:
                s = w
            else:
                t = w
        return best
