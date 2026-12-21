"""v228 mathematics reference. NumPy/float64, dense materialisation for small tests.
No model, training loader, replay buffer or gradient splitter. Not production GPU code.
"""
from dataclasses import dataclass
from itertools import combinations, product
import math
import numpy as np

EPS = 1.e-12

def dot(a,b):
    v=float(np.vdot(a,b))
    if not np.isfinite(v):raise ArithmeticError("nonfinite inner product")
    return v

def norm(a):
    return math.sqrt(max(0.,dot(a,a)))

def interval_direction(c1,c2,tol=1e-10):
    """Return a unit vector and upper/lower certificates for two PSD forms."""
    d = c1 - c2
    lo,hi = 0.,1.
    best = (-1.,None)
    upper = np.inf
    def test(t):
        nonlocal best,upper
        m = c2+t*d
        w,u = np.linalg.eigh(m)
        upper = min(upper,float(w[-1]))
        # Seek a derivative of zero on the nearly tied leading eigenspace.
        top = u[:, w >= w[-1]-tol*max(abs(w[-1]),1e-12)*0.1]
        v,r = np.linalg.eigh(top.T@d@top)
        if v[0] <= 0. <= v[-1] and v[-1]-v[0]>1.e-20:
            h = top@(math.sqrt(v[-1]/(v[-1]-v[0]))*r[:,0] +
                     math.sqrt(-v[0]/(v[-1]-v[0]))*r[:,-1])
        else:
            h = top@r[:,0 if v[0]>0 else -1]
        h /= norm(h)
        if h[np.argmax(abs(h))]<0: h = -h
        lower = min(dot(h,c1@h),dot(h,c2@h))
        if lower > best[0]: best = (lower,h.copy())
        return dot(u[:,-1],d@u[:,-1])
    test(0.)
    test(1.)
    for _ in range(64):
        if upper-best[0] <= tol*max(upper,1.e-12): break
        t = (lo+hi)/2
        slope = test(t)
        if slope>0: hi = t
        else: lo = t
    if upper-best[0] > tol*max(upper,1.e-12):
        raise ArithmeticError("no direction certificate")
    return best[1],best[0],upper

def side_basis(omega,y,r):
    # Nystrom range: Z Z^T = Y (Omega^T Y)^dagger Y^T.
    m = omega.T@y
    w,v = np.linalg.eigh((m+m.T)/2)
    ok = w>max(EPS*w[-1],0.)
    if not ok.any():return y[:,:0]
    z = y@(v[:,ok]/np.sqrt(w[ok]))
    u,s,_ = np.linalg.svd(z,full_matrices=False)
    return u[:,:min(r,int(np.sum(s>EPS*s[0])))]

@dataclass
class Record:
    L: np.ndarray
    V: np.ndarray
    B: float
    weight: float
    born: int
    z: float=0.
    def dense(self):
        return self.L@self.V.T

class Observer:
    """At a task start, create one observer per matrix. Observes only a signed
    normalized pre-correction driver and the actual committed parameter delta.
    The task length must be known; short tasks do not create a new record.
    """
    def __init__(self,shape,nsteps,seed,width=2):
        m,n = shape
        self.shape=shape
        self.steps=nsteps
        self.width=min(width,m,n)
        self.w=nsteps//10
        self.lengths=[(nsteps-2*self.w)//2,nsteps-2*self.w-(nsteps-2*self.w)//2,self.w]
        self.i=0
        rng=np.random.default_rng(seed)
        self.O=[rng.standard_normal((d,min(d,2*self.width))) for d in shape]
        self.Y=[np.zeros_like(t) for t in self.O]
        self.detail={}
        self.fractions=np.array([1./16,1./4,1./2])
        self.logtest=np.zeros(len(self.fractions))
        self.chosen=None
    def add(self,g,delta):
        if self.i>=self.steps:raise ValueError('too many steps')
        j=self.i
        self.i+=1
        if self.w==0:return
        if j<self.w:
            self.Y[0]+=g@(g.T@self.O[0])
            self.Y[1]+=g.T@(g@self.O[1])
            if self.i==self.w:
                self.u,self.v=[side_basis(o,y,self.width)for o,y in zip(self.O,self.Y)]
                d=self.u.shape[1]*self.v.shape[1]
                self.C=np.zeros((3,d,d))
                self.b=np.zeros(d)
                self.R=np.zeros((d,d))
                self.O=self.Y=None
            return
        c=(self.u.T@g@self.v).ravel()
        d=(self.u.T@delta@self.v).ravel()
        part=0 if j<self.w+self.lengths[0] else (1 if j<self.steps-self.w else 2)
        if part==2 and c.size:
            h=self.chosen[0]
            score=min(8.,math.prod(self.shape)*dot(h,c)**2)
            self.logtest+=np.log1p(self.fractions*(score-1.))
        self.C[part]+=np.outer(c,c)
        self.b+=d
        self.R+=np.outer(d,d)
        # End of the second window. Freeze h before seeing any tail sample.
        if c.size and self.i==self.steps-self.w:
            self.chosen=interval_direction(self.C[0]/self.lengths[0],self.C[1]/self.lengths[1])

    def finish(self,stage,rho=.25,gate=20.):
        """Return an eligible candidate. gate=None removes only the tail test."""
        if self.i!=self.steps: raise ValueError("incomplete task")
        if self.w==0 or self.b.size==0:return None
        c=self.C/np.array(self.lengths)[:,None,None]
        h,lower,upper=self.chosen
        loge=float(np.logaddexp.reduce(self.logtest)-math.log(len(self.fractions)))
        energies=np.einsum("i,kij,j->k",h,c,h)
        m,n=self.shape
        excess=max(0.,min(energies)-1./(m*n))
        confidence=excess/max(max(energies),EPS)
        scale=rho*math.sqrt(max(0.,(dot(h,self.b)**2+dot(h,self.R@h))/2.))
        self.detail=dict(energy=energies.tolist(),low=lower,up=upper,confidence=confidence,base=scale,log_e=loge)
        if confidence<=0. or scale<=0. or (gate is not None and loge<math.log(gate)):return None
        l=self.u@h.reshape(self.u.shape[1],self.v.shape[1])
        size=norm(l@self.v.T)
        return Record(l/size,self.v.copy(),float(scale/(math.sqrt(confidence)*size)),float(excess),stage)

def select(records,capacity=4,threshold=.001):
    """The outer loop supplies at most capacity old records plus one new one."""
    if not records:return []
    if len(records)>capacity+1:raise ValueError("one insertion at a time")
    q=np.array([[dot(x.L.T@y.L,x.V.T@y.V) for y in records] for x in records])
    for n in range(min(capacity,len(records)),0,-1):
        top=-np.inf
        best=None
        for ids in combinations(range(len(records)),n):
            eigen=np.linalg.eigvalsh(q[np.ix_(ids,ids)])
            if eigen[0]<threshold:continue
            value=np.log(eigen).sum()+sum(math.log(records[j].weight)for j in ids)
            if value>top:top,best=value,ids
        if best is not None:return [records[j]for j in best]
    return []

def root_alpha(a,b,c):
    """Nonnegative root of a*t+b*t^3=c clipped at 1."""
    if c<=0.:return 0.
    if a+b<=c:return 1.
    l,r=0.,1.
    for _ in range(60):
        t=(l+r)/2
        if (a+b*t*t)*t<c:l=t
        else:r=t
    return (l+r)/2

A0=root_alpha(1.,1.,1.)

def project(x,M,l,u):
    """Euclidean projection onto rows l <= M x <= u.
    The optional last row is -g with only an upper bound.
    Only signed multipliers of independent active rows are needed.
    This reference uses a tiny enumerator, not a large training kernel.
    """
    z=x.ravel()
    obs=M@z
    k=len(obs)
    if np.all(obs<=u) and np.all(obs>=l):return x.copy(),np.zeros(k)
    gram=M@M.T
    # Try the visibly violated faces first, then enumerate the other faces.
    signs=np.where(obs>u,1,np.where(obs<l,-1,0))
    options=[(0,1,-1) if np.isfinite(j) else (0,1)for j in l]
    def patterns():
        yield signs
        for s in product(*options):
            if any(s):yield np.asarray(s)
    for s in patterns():
        idx=np.flatnonzero(s)
        if not len(idx):continue
        b=np.where(s[idx]>0,u[idx],l[idx])
        y=np.zeros(k)
        try:y[idx]=np.linalg.solve(gram[np.ix_(idx,idx)],obs[idx]-b)
        except np.linalg.LinAlgError:continue
        if (s[idx]*y[idx]<-1.e-11).any():continue
        y[idx]=s[idx]*np.maximum(0.,s[idx]*y[idx])
        out=z-M.T@y
        at=M@out
        if (at<l-1.e-10).any() or (at>u+1.e-10).any():continue
        if np.max(abs(at[idx]-b))>1.e-10:continue
        return out.reshape(x.shape),y
    raise ArithmeticError("projection could not be certified")

def build(g,A,l,u,tau=.95):
    """g is unit negative total gradient. Bounds are in units of s."""
    if not (0.<=tau<=1. and np.all(l<=0) and np.all(u>=0)):raise ValueError('bounds')
    assert abs(norm(g)-1.)<1e-10
    # The reference ray is feasible even when the full gradient ray is blocked.
    q=g@g.T
    beta=1./dot(q,q)
    ray=A0
    v,_=project(ray*g,A,l,u)
    r=v@v.T
    z=v*root_alpha(dot(v,v),beta*dot(r,r),dot(g,v))
    p=tau*dot(g,z)
    return beta,z,p,np.vstack([A,-g.ravel()]),np.r_[l,-np.inf],np.r_[u,-p]

def objective(x,g,beta):
    gram=x@x.T
    return .5*dot(x,x)+.25*beta*dot(gram,gram)-dot(g,x)

def certificate(x,g,beta,M,l,u):
    """For feasible x return the strong-convexity bound, chord, multipliers."""
    h=x+beta*((x@x.T)@x)-g
    z,y=project(x-h,M,l,u)
    residual=h+(M.T@y).reshape(g.shape)
    # Avoid multiplying zero by an infinite lower bound.
    slack=dot(y,np.where(y<0,l,u)-M@x.ravel())
    bound=.5*dot(residual,residual)+slack
    if bound < -1.e-9:
        raise ArithmeticError("negative bound: check feasibility and roundoff")
    return max(0.,bound),z-x,y

def chord(x,d,g,beta):
    """Only scalar calculations in the bisection loop."""
    gram=x@x.T
    cross=x@d.T+d@x.T
    dd=d@d.T
    c0=dot(x+beta*(gram@x)-g,d)
    c1=dot(d,d)+beta*(.5*dot(cross,cross)+dot(gram,dd))
    c2=1.5*beta*dot(cross,dd)
    c3=beta*dot(dd,dd)
    if c0>=0.:return x.copy()
    left,right=0.,1.
    if c0+c1+c2+c3>0.:
        for _ in range(14):
            mid=(left+right)/2.
            if c0+mid*(c1+mid*(c2+c3*mid))<0:left=mid
            else:right=mid
        t=(left+right)/2.
    else:t=1.
    safe=1./(1.+12.*beta)
    def reduction(a):return a*(c0+a*(.5*c1+a*(c2/3.+a*.25*c3)))
    return x+min([0.,safe,t],key=reduction)*d

def solve(g,A,l,u,tau=.95,rel=.005,absolute=1e-8,limit=32):
    """Rows of A are flattened unit matrices. Inputs use step-scaled bounds."""
    beta,z,p,M,L,U=build(g,A,l,u,tau)
    x=z.copy()
    for i in range(limit+1):
        f=objective(x,g,beta)
        err,d,y=certificate(x,g,beta,M,L,U)
        if norm(x)<=1.+1.e-12 and err<=absolute+rel*max(0.,-f):break
        if i==limit:raise ArithmeticError("iteration limit without certificate")
        x=chord(x,d,g,beta)
    return x,dict(it=i,objective=f,bound=err,floor=p,driver=dot(g,x),beta=beta)

def step(W,G,scale,bank,observer=None,tau=.95):
    """Checked reference write. The caller owns the parameters and task schedule.
    On failure: raise, never silently accept an uncertified optimizer step.
    Real GPU code must handle mixed precision and failure accounting separately.
    """
    if W.shape!=G.shape or W.ndim!=2 or not np.issubdtype(W.dtype,np.floating):
        raise ValueError("expected matching floating-point matrix parameters")
    if scale<0 or not math.isfinite(scale) or not np.isfinite(G).all() or not np.isfinite(W).all():
        raise ValueError("invalid input")
    grad=G.astype(np.float64)
    g=-grad/norm(grad) if norm(grad)>0 else grad
    if scale==0 or norm(grad)==0:
        if observer is not None:observer.add(g,np.zeros_like(g))
        return W.copy(),dict(it=0,zero=True)
    A=np.stack([r.dense().ravel() for r in bank]) if bank else np.empty((0,W.size))
    B=np.array([r.B for r in bank],dtype=float)
    z=np.array([r.z for r in bank],dtype=float)
    l=(-B-z)/scale
    u=(B-z)/scale
    x,info=solve(g,A,l,u,tau=tau)
    M=np.vstack([A,-g.ravel()])
    L=np.r_[l,-np.inf]
    U=np.r_[u,-info['floor']]
    for pad in [0.,5e-6,5e-5]:
        margins=np.minimum(.125*(u-l),pad)
        try:
            trial=project(x,A,l+margins,u-margins)[0] if pad else x
        except ArithmeticError:continue
        proposal=(W.astype(np.float64)+scale*trial).astype(W.dtype)
        delta=proposal.astype(np.float64)-W.astype(np.float64)
        actual=delta/scale
        new=z+A@delta.ravel()
        if not np.all(np.isfinite(actual)) or np.any(abs(new)>B):continue
        if norm(actual)>1. or dot(g,actual)<info['floor']:continue
        if np.any(M@actual.ravel()>U) or np.any(M@actual.ravel()<L):continue
        bound,_,_=certificate(actual,g,info['beta'],M,L,U)
        value=objective(actual,g,info['beta'])
        if value>0 or bound>1e-8+.005*max(0.,-value):continue
        for r,t in zip(bank,new): r.z=float(t)
        if observer is not None:observer.add(g,delta)
        info.update(actual_bound=bound,actual_value=value,pad=pad,actual_gain=dot(g,actual))
        return proposal,info
    raise ArithmeticError("no certified representable write")
