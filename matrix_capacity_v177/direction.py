"""Log-determinant directional step with fixed-depth short-side arithmetic."""
import math
import torch


def tr(a):
    return a.transpose(-1,-2)


def sq(a):
    return a.square().sum((-2,-1),keepdim=True)


def shrink(x):
    return 2/(1+(1+4*x.clamp_min(0)).sqrt())


class Polynomial:
    def __init__(self,device,dtype):
        k=torch.arange(32,device=device,dtype=torch.float64)
        a=(k+.5)*(math.pi/32)
        self.nodes=((1-a.cos())*.5).to(dtype)
        transform=torch.cos(a[:,None]*k[None,:])/16
        transform[:,0]*=.5
        self.map=transform.to(dtype)
        self.eyes={}

    def __call__(self,s):
        m=s.size(-1)
        if m not in self.eyes:
            self.eyes[m]=torch.eye(m,dtype=s.dtype,device=s.device)
        eye=self.eyes[m]
        s2=s@s
        h=sq(s2).sqrt().sqrt().clamp_min(1e-10)*1.0001
        c=(shrink(h*self.nodes).sqrt()@self.map).split(1,dim=-1)
        t=eye-2*s/h
        t2=eye-8*s/h+8*s2/h.square()
        t3=2*(t2@t)-t
        t4=2*(t2@t2)-eye
        t8=2*(t4@t4)-eye
        t16=2*(t8@t8)-eye

        def partial(a):
            b=a[0]*eye+(a[1]-a[7])*t+(a[2]-a[6])*t2+(a[3]-a[5])*t3+a[4]*t4
            return b+2*t4@(a[5]*t+a[6]*t2+a[7]*t3)

        def half(a):
            lo=partial([a[0]]+[a[i]-a[16-i] for i in range(1,8)])
            hi=partial([.5*a[8],*a[9:]])
            return lo+2*t8@hi

        left=half([c[0]]+[c[i]-c[32-i] for i in range(1,16)])
        right=half([.5*c[16],*c[17:]])
        p=left+2*(t16@right)
        return tr(p)@p+1e-5*eye


def allocate(h,shuffled,seed):
    """A normalized positive short-side matrix square root. Boundary only."""
    a=h.double().cpu()
    n=a.size(-1)
    assert torch.isfinite(a).all()
    vals,vec=torch.linalg.eigh((a+tr(a))*.5)
    assert vals.min()>-1.e-4
    diag=1/(1+vals.clamp_min(0))
    diag=diag/diag.mean(-1,keepdim=True)
    b=(vec*diag.sqrt()[:,None,:])@tr(vec)
    if shuffled:
        rng=torch.Generator().manual_seed(seed)
        p=torch.stack([torch.randperm(n,generator=rng) for _ in range(a.size(0))])
        signs=2*torch.randint(2,p.size(),generator=rng)-1
        b=b.gather(1,p[:,:,None].expand_as(b)).gather(2,p[:,None,:].expand_as(b))
        b=b*signs[:,:,None]*signs[:,None,:]
    assert (sq(b)/n-1).abs().max()<1e-10
    return b.to(h).contiguous(),float(diag.min()),float(diag.max())


def step(g,b,approx,rms):
    z=g if b is None else b@g
    m,n=g.shape[-2:]
    energy=sq(g)
    s=(z@tr(z))*(m/energy.clamp_min(1e-24))
    y=approx(s)@z
    x=y if b is None else b@y
    d=x*(-rms*math.sqrt(m*n)/sq(x).sqrt().clamp_min(1e-20))
    return d,sq(z)/energy.clamp_min(1e-24)
