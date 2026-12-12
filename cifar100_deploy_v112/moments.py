"""Two supervised training risks in the same coordinates as the deployed ridge head."""
import torch
from torch.nn import functional as F


class Orthogonal(torch.autograd.Function):
    """Derivative of the polar factor; no division by singular-value differences."""
    @staticmethod
    def forward(ctx,c):
        left,s,vt=torch.linalg.svd(c,full_matrices=False)
        if s[-1]<=1.e-12*s[0]:
            raise ValueError("unresolved polar factor")
        ctx.save_for_backward(left,s,vt)
        return left@vt

    @staticmethod
    def backward(ctx,g):
        left,s,vt=ctx.saved_tensors
        x=left.T@g@vt.T
        return left@((x-x.T)/(s[:,None]+s[None,:]))@vt


def center(z,onehot):
    return z-onehot@((onehot.T@z)/onehot.sum(0)[:,None])


class Risk:
    """The input of terms() is a matrix of unit vectors, not raw features."""
    def __init__(self,head,source,labels):
        k=int(head.active)
        d=head.gram.shape[0]
        if k<10 or k%10 or labels.min()!=k or labels.max()!=k+9:
            raise ValueError("a complete arrival group and nonempty history are required")
        self.y=F.one_hot(labels,k+10).double()
        self.g=self.y[:,k:]
        if not torch.all(self.g.sum(0)>0):
            raise ValueError("missing class")
        a=head.gram.new_empty((d+1,d+1))
        a[:d,:d]=head.gram
        a[d,:d]=a[:d,d]=head.rhs.sum(1)
        a[-1,-1]=head.counts.sum()
        h=head.gram.new_zeros(d+1,k+10)
        h[:d,:k]=head.rhs[:,:k]
        h[d,:k]=head.counts[:k]
        self.old=a
        self.cross=h
        self.dim=d
        self.eye=torch.eye(d,device=a.device,dtype=a.dtype)
        self.mask=F.pad(self.eye,(0,1,0,1))
        self.x=center(F.normalize(source.double(),dim=1),self.g)
        self.ridge=self.x.square().sum()/d

    def terms(self,z,detach=False,detail=False):
        q=Orthogonal.apply(self.x.T@center(z,self.g)+self.ridge*self.eye)
        if detach:
            q=q.detach()
        # Move current features to the old frame instead of transporting the old moments.
        v=F.pad(z@q.T,(0,1),value=1.)
        gram=self.old+v.T@v
        rhs=self.cross+v.T@self.y
        total=gram[-1,-1]
        rho=((gram[:-1,:-1].trace()-gram[-1,:-1].square().sum()/total)/self.dim).clamp_min(1.e-14)
        a=gram+rho*self.mask
        inv=torch.linalg.inv(a)
        weights=inv@rhs
        n=self.old[-1,-1]
        old=(n+((self.old@weights-2*self.cross)*weights).sum())/n
        leverage=((v@inv)*v).sum(1)
        if not leverage.max()<1.-1.e-10:
            raise ArithmeticError("unstable case deletion")
        residual=(v@weights-self.y)/(1.-leverage[:,None])
        current=residual.square().sum()/len(v)
        result=torch.stack((old,current))
        if not torch.isfinite(result).all():
            raise ArithmeticError("non-finite readout risk")
        if detail:
            return result,(q,weights,rho,leverage)
        return result

    def evaluate(self,x):
        return self.terms(F.normalize(x.double(),dim=1)).tolist()

    @torch.enable_grad()
    def differentiate(self,x,detach=False):
        z=F.normalize(x.detach().double(),dim=1).requires_grad_()
        r=self.terms(z,detach)
        u=torch.autograd.grad(r[0],z,retain_graph=True)[0]
        v=torch.autograd.grad(r[1],z)[0]
        return r.detach().tolist(),(u,v)
