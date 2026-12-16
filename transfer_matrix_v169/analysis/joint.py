"""After-study derivation. Small, stateless NumPy reference, no training code."""
from dataclasses import dataclass
import numpy as np
from spectral import corrected


def inner(a,b):
    return float(np.sum(a*b))


def quartic(s):
    p=np.arcsinh(1.5*np.sqrt(3*s))/3
    return 3/(3+4*np.sinh(p)**2)


def metric(g,variant="corrected",eps=1e-4):
    """M in (0,I]. The exact variant is for comparison only."""
    m=g.shape[0]
    ss=inner(g,g)
    eye=np.eye(m)
    if not ss:
        return eye
    s=(m/ss)*(g@g.T)
    assert variant in ("exact","short","corrected")
    if variant=="exact":
        v,z=np.linalg.eigh(s)
        return (z*quartic(v.clip(min=0)))@z.T
    # Orthogonally invariant upper bound. Reuse the square for the polynomial.
    square=s@s
    bound=np.sqrt(np.linalg.norm(square,'fro'))*(1+1e-12)
    if variant=="corrected":
        return corrected(s,square,bound,quartic,eps)
    z=2*s/bound-eye
    angles=np.pi*(np.arange(8)+0.5)/8
    samples=np.sqrt(quartic(0.5*bound*(1+np.cos(angles))))
    a=np.cos(np.arange(8)[:,None]*angles)@samples/4
    a[0]*=.5
    # Evaluate the degree-seven interpolant via a split at degrees two and four.
    c=np.polynomial.chebyshev.cheb2poly(a)
    z2=eye-4*s/bound+4*square/bound**2
    z4=z2@z2
    low=c[0]*eye+c[1]*z+z2@(c[2]*eye+c[3]*z)
    high=c[4]*eye+c[5]*z+z2@(c[6]*eye+c[7]*z)
    p=low+z4@high
    # Never amplify every direction to make the largest interpolated value one.
    return (p.T@p+eps*eye)/(max(1.,np.sum(np.abs(a)))**2+eps)


@dataclass
class Sketch:
    # V: n x r. R: m x r, represented targets for W V. weights: r.
    basis: np.ndarray
    targets: np.ndarray
    weights: np.ndarray

    def residual(self,w):
        return w@self.basis-self.targets


def merge(previous,w,v,rank):
    """Streaming right action. Use (W.T,U) to update the left action."""
    a,z=v,w@v
    if previous is not None:
        t=np.sqrt(previous.weights)
        a=np.concatenate((previous.basis*t,a),1)
        z=np.concatenate((previous.targets*t,z),1)
    u,s,vt=np.linalg.svd(a,full_matrices=False)
    k=min(rank,int(np.sum(s>max(a.shape)*np.finfo(s.dtype).eps*s[0])))
    assert k>=1
    return Sketch(u[:,:k],(z@vt[:k].T)/s[:k],s[:k]**2)


@dataclass
class Step:
    """One block. The two sketches are optional. Anchors remain fixed in a task."""
    g: np.ndarray
    m: np.ndarray
    b: np.ndarray
    left: Sketch|None
    right: Sketch|None
    # The two forces are the derivatives of the compressed response energies.
    forces: tuple
    returns: tuple
    b_actions: tuple
    k: np.ndarray|None

    @staticmethod
    def prepare(g,w,eta,left=None,right=None,variant="corrected"):
        assert eta>0 and g.shape==w.shape
        m=metric(g,variant)
        b=-eta*(m@g)
        k=None if left is None else left.basis.T@m@left.basis
        obj=Step(g,m,b,left,right,(),(),(),k)
        force_l=force_r=return_l=return_r=None
        if right is not None:
            force_r=right.residual(w)*(right.weights/right.weights.max())
            return_r=m@force_r
        if left is not None:
            d=obj.off_right(left.residual(w.T).T)
            force_l=(left.weights/left.weights.max())[:,None]*d
            return_l=k@force_l
        obj.forces=(force_l,force_r)
        obj.returns=(return_l,return_r)
        obj.b_actions=obj.actions(b)
        return obj

    def off_right(self,x):
        if self.right is None:
            return x
        v=self.right.basis
        return x-(x@v)@v.T

    def actions(self,x):
        left=None if self.left is None else self.off_right(self.left.basis.T@x)
        right=None if self.right is None else x@self.right.basis
        return left,right

    def lift(self,side,a):
        if side==1:
            return a@self.right.basis.T
        return (self.m@self.left.basis)@np.linalg.solve(self.k,self.off_right(a))

    def channels(self):
        for i,a in enumerate(self.b_actions):
            if a is not None:
                yield i,a,self.forces[i],self.returns[i]

    def coefficients(self,eta):
        # A B has metric norm squared < -eta G, A* A B >.
        for i,a,h,r in self.channels():
            e=inner(-eta*self.g,self.lift(i,a))
            c=max(0.,-inner(a,h))
            yield e,c,inner(h,r)

    def proposal(self,alpha,rho):
        x=alpha*self.b
        for i,a,h,r in self.channels():
            d=inner(h,r)
            s=0. if d<=0 else np.clip(-alpha*inner(a,h)/d,0.,1.)
            x=x-rho*self.lift(i,alpha*a+s*r)
        return x


def multiplier(total,coefficients,rho):
    """One sort and a scan of at most two positive breakpoints per matrix."""
    assert 0<=rho<1
    if total==0:
        return 1.
    base=total-rho*sum(e for e,c,d in coefficients)
    assert base>0
    events=sorted((d/c,rho*c,rho*c*c/d) for e,c,d in coefficients if c>0 and d>0)
    slope=base+sum(u[2] for u in events)
    intercept=0.
    for threshold,level,loss in events:
        if total<=slope*threshold+intercept:
            break
        intercept+=level
        slope-=loss
    return (total-intercept)/slope


def solve(blocks,eta,penalty=1.,variant="corrected"):
    """Each item is (gradient, weight, left sketch or None, right sketch or None)."""
    assert eta>0 and 0<=penalty<np.inf
    steps=[Step.prepare(g,w,eta,l,r,variant) for g,w,l,r in blocks]
    total=sum(inner(-eta*q.g,q.b) for q in steps)
    terms=[term for q in steps for term in q.coefficients(eta)]
    rho=penalty/(1+penalty)
    alpha=multiplier(total,terms,rho)
    return [q.proposal(alpha,rho) for q in steps],alpha,steps
