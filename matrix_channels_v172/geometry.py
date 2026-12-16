"""Short-side spectral metric and the exact piecewise-linear global multiplier."""
import math
import torch


def tr(x):
    return x.transpose(-2,-1)


def inner(x,y):
    return (x*y).sum((-2,-1),keepdim=True)


def cubic(x):
    """Positive root of w+x w^3=1."""
    z=torch.asinh(1.5*(3*x.clamp_min(0)).sqrt())/3
    return 3/(3+4*torch.sinh(z).square())


class Metric:
    """Degree-15 polynomial in a short Gram matrix, squared and bounded."""
    def __init__(self,device,dtype):
        k=torch.arange(16,device=device,dtype=torch.float64)
        u=(k+.5)*math.pi/16
        self.nodes=((1-u.cos())*.5).to(dtype)
        transform=torch.cos(u[:,None]*k[None,:])/8
        transform[:,0]*=.5
        self.map=transform.to(dtype)
        self.identities={}

    def __call__(self,g):
        m=g.shape[-2]
        if m not in self.identities:
            self.identities[m]=torch.eye(m,device=g.device,dtype=g.dtype)
        eye=self.identities[m]
        gram=(g@tr(g))*(m/inner(g,g).clamp_min(1e-24))
        square=gram@gram
        # Frobenius norm of S^2 and infinity norm of S give two safe bounds.
        h=torch.minimum(gram.abs().sum(-1,keepdim=True).amax(-2,keepdim=True),
                        inner(square,square).sqrt().sqrt()).clamp_min(1e-12)*1.00002
        coeff=cubic(h*self.nodes).sqrt()@self.map
        norm=coeff.abs().sum(-1,keepdim=True).clamp_min(1).square()
        c=coeff.split(1,dim=-1)
        t=eye-2*gram/h
        t2=eye-8*gram/h+8*square/h.square()
        t3=2*(t2@t)-t
        t4=2*(t2@t2)-eye
        t8=2*(t4@t4)-eye

        def half(a):
            z=a[0]*eye+(a[1]-a[7])*t+(a[2]-a[6])*t2+(a[3]-a[5])*t3+a[4]*t4
            return z+2*(t4@(a[5]*t+a[6]*t2+a[7]*t3))

        p=half([c[0]]+[c[j]-c[16-j] for j in range(1,8)])+2*(t8@half([.5*c[8]]+list(c[9:])))
        return (tr(p)@p+1e-4*eye)/(norm+1e-4)


def pinch(metric,u):
    """Remove cross terms between span(u) and its orthogonal complement."""
    a=metric@u
    small=tr(u)@a
    off=(a-u@small)@tr(u)
    return metric-off-tr(off),small


def multiplier(total,energy,c,d,rho):
    """Find the first segment containing the solution. All scalar sums in FP64."""
    # total is scalar. One entry in each other tensor per channel.
    base=total-rho*energy.sum()
    slope0=c*(c/d.clamp_min(1e-100))
    upper=1/(1-rho)
    points=torch.where(c>0,d/c.clamp_min(1e-100),upper+1)
    points,ids=points.sort()
    prefix=lambda x:torch.cat((total.new_zeros(1),x[ids].cumsum(0)))
    slopes=base+rho*(slope0.sum()-prefix(slope0))
    estimates=(total-rho*prefix(c))/slopes.clamp_min(1e-100)
    # A root to the right of a breakpoint stays to its right after saturation.
    index=(estimates[:-1]>points).long().sum().reshape(1)
    alpha=estimates.gather(0,index)[0].clamp(1.,upper)
    return alpha,(alpha*c/d.clamp_min(1e-100)).clamp(0.,1.)


def prepare(g,w,memory,metric,eta,signed):
    """Return proposal and sufficient channel scalars for a batch of matrices."""
    left,right=memory
    u,jl,wl=left
    v,jr,wr=right
    m,k=pinch(metric,u)
    b=-eta*(m@g)
    br=b@v
    gr=g@v
    # The right subspace owns the intersection. No dense long-side projector.
    def complement(z):
        return z-(z@v)@tr(v)
    bl=complement(tr(u)@b)
    gl=complement(tr(u)@g)
    total=-eta*inner(g,b)
    er=-eta*inner(gr,br)
    el=-eta*inner(gl,bl)
    if signed:
        hr=(w@v-jr)*wr
        hl=complement(tr(u)@w-tr(jl))*tr(wl)
        cr=m@hr
        cl=k@hl
        a=(-inner(br,hr)).relu()
        z=(-inner(bl,hl)).relu()
        d=inner(hr,cr).relu()
        h=inner(hl,cl).relu()
    else:
        cr=torch.zeros_like(br)
        cl=torch.zeros_like(bl)
        a=z=d=h=torch.zeros_like(er)
    stats=torch.cat((total,er,el,a,z,d,h),dim=-1).reshape(-1,7).double()
    return stats,(b,u,v,br,bl,cr,cl)


def solve(blocks,penalty):
    rho=penalty/(1+penalty)
    stats=torch.cat([item[0] for item in blocks],0)
    total=stats[:,0].sum()
    e,c,d=(stats[:,i:i+2].reshape(-1) for i in (1,3,5))
    alpha,s=multiplier(total,e,c,d,rho)
    fraction=e.sum()/total.clamp_min(1e-100)
    error=((alpha*(total-rho*e.sum())+rho*(s*c).sum())-total).abs()/total.clamp_min(1e-100)
    rate=(s>0).double().mean()
    credit=(s*c).sum()/total.clamp_min(1e-100)
    obs=torch.stack((fraction,alpha,rate,credit,error))
    out=[]
    sizes=[z[0].size(0) for z in blocks]
    for (_,data),r in zip(blocks,s.reshape(-1,2).split(sizes),strict=True):
        b,u,v,br,bl,cr,cl=data
        a=alpha.to(b.dtype)
        sr,sl=r.to(b.dtype).reshape(-1,2,1,1).unbind(1)
        out.append(a*b-rho*((a*br+sr*cr)@tr(v)+u@(a*bl+sl*cl)))
    return out,obs,total
