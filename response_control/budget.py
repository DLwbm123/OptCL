"""Closed reduction of a convex step problem with one product and one radius.

The inputs are two 3 by 3 Gram matrices in the order (base step, past, gradient).
The two rows of the answer apply to protected and complementary vectors.
"""
import math
import numpy as np


def obstruction(grams,cumulative=True):
    """Is it possible to zero the linearized history while preserving both budgets?"""
    p,f=grams
    d2=max(0.,float(p[0,0]+f[0,0]))
    gp,gf=max(0.,float(p[2,2])),max(0.,float(f[2,2]))
    g=gp+gf
    s=float(p[0,2]+f[0,2])
    pc=max(0.,float(p[1,1])) if cumulative else 0.
    b=float(p[1,2]) if cumulative else 0.
    excess=max(0.,math.sqrt(pc)-math.sqrt(d2))
    if gp>0.:
        width=math.sqrt(max(0.,d2-s*s/g)*gp*gf/g)
        signed=max(0.,abs(b+s*gp/g)-width)/math.sqrt(gp)
    else:
        signed=0.
    blocked=pc>d2 or (s+b)**2>max(0.,d2-pc)*gf
    return bool(blocked),max(excess,signed)**2


def solve(grams, keep=True, cumulative=True):
    p,f=grams
    d2=max(0.,p[0][0]+f[0][0])
    if d2==0.:
        return ((1.,0.,0.),(1.,0.,0.)),1.
    z=1. if cumulative else 0.
    gp,gf=max(0.,p[2][2]),max(0.,f[2][2])
    s=p[0][2]+f[0][2]
    if gp+gf==0. or not keep:
        s=gp=gf=0.
    elif s*s>=(1.-1.e-10)*d2*(gp+gf):
        # This spherical slice has collapsed to (numerically) one point.
        return ((1.,0.,0.),(1.,0.,0.)),0.
    up=max(0.,p[0][0]+z*(p[1][1]-2.*p[0][1]))
    uf=max(0.,f[0][0])
    tp,tf=p[0][2]-z*p[1][2],f[0][2]

    def point(t):
        beta=1./(1.+t)
        h=(t*(tf+beta*tp)-s)/(gf+beta*gp) if gp+gf else 0.
        size=t*t*uf-2.*t*h*tf+h*h*gf + beta*beta*(t*t*up-2.*t*h*tp+h*h*gp)
        return size,h

    t=1.
    size,h=point(t)
    if size>d2:
        lo,hi=0.,1.
        for _ in range(40):
            mid=.5*(lo+hi)
            if point(mid)[0]>d2:
                hi=mid
            else:
                lo=mid
        t=lo
        size,h=point(t)
    if not math.isfinite(size+h) or size>d2*(1.+1.e-7):
        raise ArithmeticError("invalid trust region solution")
    w=1./(1.+t)
    return ((t*w,-z*t*w,-h*w),(t,0.,-h)),t


def evaluate(grams, coeff, cumulative=True):
    """Return the objective, squared length and signed first-order change."""
    val=travel=derivative=0.
    e=np.eye(3)
    for k,(a,g) in enumerate(zip(np.asarray(coeff),np.asarray(grams))):
        travel+=a@g@a
        derivative+=a@g@e[2]
        v=a-e[0]
        val+=v@g@v
        if k==0:
            u=a+e[1] if cumulative else a
            val+=u@g@u
    return val,travel,derivative
