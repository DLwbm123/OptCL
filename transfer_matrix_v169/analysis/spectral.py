"""Bounded, fixed-depth polynomial metric. No large decomposition or matrix inverse."""
import numpy as np


def transform(y):
    n=len(y)
    angles=np.pi*(np.arange(n)+.5)/n
    coeff=np.cos(np.arange(n)[:,None]*angles)@y*(2/n)
    coeff[0]*=.5
    return coeff


def split(a):
    """p = low + T_h high, where T is the Chebyshev polynomial."""
    h=len(a)//2
    low=a[:h].copy()
    high=2*a[h:].copy()
    high[0]*=.5
    low[1:]-=a[:h:-1]
    return low,high


def plan(bound,fn,eps=1e-4):
    # Spectral polynomial p has degree 15. The cubic residual has degree 91.
    t=np.cos(np.pi*(np.arange(16)+.5)/16)
    a=transform(np.sqrt(fn(.5*bound*(1+t))))
    denom=max(1.,np.sum(np.abs(a)))**2+eps
    n=92
    u=np.cos(np.pi*(np.arange(n)+.5)/n)
    z=(np.polynomial.chebyshev.chebval(u,a)**2+eps)/denom
    res=1-z-(.5*bound*(1+u))*z**3
    upper=np.sum(np.abs(transform(res)))
    damping=.99/max(.99,upper)
    return a,denom,damping


def corrected(s,square,bound,fn,eps=1e-4):
    a,denom,damping=plan(bound,fn,eps)
    eye=np.eye(len(s))
    t1=2*s/bound-eye
    t2=eye-8*s/bound+8*square/bound**2
    t3=2*(t2@t1)-t1
    t4=2*(t2@t2)-eye
    t8=2*(t4@t4)-eye
    def short(c):
        return c[0]*eye+c[1]*t1+c[2]*t2+c[3]*t3
    def half(c):
        low,high=split(c)
        return short(low)+t4@short(high)
    left,right=split(a)
    p=half(left)+t8@half(right)
    z=(p.T@p+eps*eye)/denom
    z2=z@z
    r=eye-z-(s@z)@z2
    y=z@(eye+(damping/3)*((eye+2*z2)@r))
    return .5*(y+y.T)


def scalar(v,bound,fn,eps=1e-4):
    """Evaluate on sample eigenvalues without assembling a square test matrix."""
    a,denom,damping=plan(bound,fn,eps)
    z=(np.polynomial.chebyshev.chebval(2*v/bound-1,a)**2+eps)/denom
    r=1-z-v*z**3
    return z,z*(1+(damping/3)*(1+2*z*z)*r)
