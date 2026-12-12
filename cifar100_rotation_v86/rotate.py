"""An isometric compromise for all upstream feature gradients, using at most 18 axes."""
import numpy as np


def contrast_frame(w):
    """Polar factor of rows in orthonormal Helmert coordinates, returned as columns."""
    k,d=w.shape
    if k<2 or k>d:
        raise ValueError("invalid head")
    h=np.zeros((k,k-1))
    for i in range(1,k):
        h[:i,i-1]=1
        h[i,i-1]=-i
    h/=np.linalg.norm(h,axis=0)
    a,s,v=np.linalg.svd(w.T@h,full_matrices=False)
    if s[-1]<=s[0]*1.e-10:
        raise ArithmeticError("degenerate class contrast")
    return a@v


def extension(u,v):
    """Minimum-Frobenius skew generator subject to S(u+v)=v-u."""
    z=u+v
    y=v-u
    a,s,b=np.linalg.svd(z,full_matrices=False)
    if s[-1]<1.e-8:
        raise ArithmeticError("antipodal direction")
    beta=((y@b.T)/s)@a.T
    skew=beta-beta.T@(np.eye(len(z))-a@a.T)
    skew=(skew-skew.T)/2
    eye=np.eye(len(u))
    return np.linalg.solve(eye-skew,eye+skew)


def rotation(native,guide,mode):
    """Return L,R acting on a column by x + L(R-I)L^T x."""
    assert mode in ("midpoint","direct","local")
    d=native.shape[1]
    try:
        left=contrast_frame(native.astype(np.float64))
        right=contrast_frame(guide.astype(np.float64))
        l=np.linalg.qr(np.column_stack([left,right]),mode="reduced")[0]
        u,v=l.T@left,l.T@right
        end=extension(u,v)
    except ArithmeticError:
        return np.zeros((d,1)),np.eye(1),dict(fallback=True)
    eye=np.eye(len(end))
    a,s,b=np.linalg.svd(eye+end)
    mid=a@b
    mat=end if mode=="direct" else mid
    c=float(s.min()/2)
    err=max(np.linalg.norm(end@u-v),np.linalg.norm(end.T@end-eye),
            np.linalg.norm(mid@mid-end),np.linalg.norm(mid.T@mid-eye),
            abs(np.linalg.norm(mid-eye,2)-np.sqrt(max(0.,2.-2.*c))))
    assert err<1.e-6
    return l,mat,dict(fallback=False,cert=err,cosine_bound=c,
                      native_guide=float((u*v).sum()/u.shape[1]),
                      min_guide=float(np.linalg.eigvalsh((end+end.T)/2)[0]))
