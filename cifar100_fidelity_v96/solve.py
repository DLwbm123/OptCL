"""A Frobenius trust region with fixed action on an old input space."""
import numpy as np
import torch


def basis(x):
    if x.shape[1]==0:
        return x
    u,s,_=np.linalg.svd(x,full_matrices=False)
    return u[:,s>s[0]*1.e-9]


def prepare(old,current):
    """History is uncentred. The intended response is measured on class contrasts."""
    p=basis(old)
    b=current-current.mean(1,keepdims=True)
    rho=float(np.sum(b*b)/len(b))
    r=p.T@b
    novel=b-p@r
    q,s,vh=np.linalg.svd(novel,full_matrices=False)
    ok=s>1.e-9*np.linalg.norm(b)
    q,s,vh=q[:,ok],s[ok],vh[ok]
    if len(s):
        # Remove numerical overlap when old directions nearly span the design.
        q=np.linalg.qr(q-p@(p.T@q),mode="reduced")[0]
        u,s,vh=np.linalg.svd(q.T@b,full_matrices=False)
        q=q@u
    return p,q,s,vh,r,b,rho


def tensorize(parts,device):
    return tuple(torch.as_tensor(x,device=device,dtype=torch.float64) if isinstance(x,np.ndarray)
                 else x for x in parts)


def multiplier(num2,den,cap):
    """Solve all radius equations at once. All inputs have been divided by rho."""
    assert np.isfinite(num2).all() and np.isfinite(den).all()
    assert (den>=1.).all() and (cap>0.).all()

    def energy(lam):
        return (num2/(den+lam[:,None])**2).sum(1)
    lo=np.zeros_like(cap)
    active=energy(lo)>cap
    hi=np.where(active,np.sqrt(num2.sum(1)/cap),0.)
    for _ in range(56):
        mid=(lo+hi)*.5
        high=energy(mid)<=cap
        hi=np.where(high,mid,hi)
        lo=np.where(high,lo,mid)
    return hi


def form(delta,a,parts):
    p,q,s,vh,r,b,rho=parts
    if a<=1.e-9 or a>=1.-1.e-12 or rho<=1.e-26 or len(s)==0:
        return None
    dp,dq=delta@p,delta@q
    total=delta.square().sum()
    available=(total-dp.square().sum()).clamp_min(0.)
    rem=(available-dq.square().sum()).clamp_min(0.)
    target=dq*s+(1.-a)*(dp@(r@vh.T))
    num=target*(s/rho)+dq
    den=1.+s.square()/rho
    coeffs=torch.cat((num.square().sum(0),rem.view(1),den,total.view(1),available.view(1)))
    return (coeffs,dp,dq,num,den)


def solve_all(problems):
    """Entries are (proposal matrix, retention, prepared design).
    Keep only skinny factors and diagnostics on the device.
    """
    solutions=[None]*len(problems)
    chosen=[]
    for i,(delta,a,parts) in enumerate(problems):
        result=form(delta,a,parts)
        if result is not None:
            chosen.append((i,result))
    if not chosen:
        return solutions
    cpu=torch.cat([r[0] for _,r in chosen]).cpu().numpy()
    ranks=[len(r[-1]) for _,r in chosen]
    n=len(ranks)
    num2=np.zeros((n,max(ranks)+1))
    den=np.ones_like(num2)
    cap=np.zeros(n)
    j=0
    for t,((index,_),rank) in enumerate(zip(chosen,ranks)):
        a=problems[index][1]
        num2[t,:rank+1]=cpu[j:j+rank+1]
        j+=rank+1
        den[t,:rank]=cpu[j:j+rank]
        j+=rank
        total,avail=cpu[j:j+2]
        j+=2
        if avail>1.e-14*max(1.e-30,total):
            cap[t]=a*a*avail
    assert j==len(cpu)
    lam=multiplier(num2,den,np.where(cap>0.,cap,1.))
    for t,(index,(_,dp,dq,num,denom)) in enumerate(chosen):
        if cap[t]==0.:
            continue
        delta,a,parts=problems[index]
        p,q,s,vh,r,b,rho=parts
        beta=float(lam[t])
        z=num/(denom+beta)
        orth=1./(1.+beta)
        corrected=orth*delta
        corrected.addmm_(dp,p.T,alpha=a-orth)
        corrected.addmm_(z-orth*dq,q.T)
        solutions[index]=(corrected,beta*rho)
    return solutions


def certificate(d,a,parts,x,lam):
    p,q,s,vh,r,b,rho=parts
    y=a*d
    diff=x-y
    norm=lambda z:z.square().sum()
    before=norm((d-y)@b)
    after=norm((d-x)@b)
    free=norm(y)-norm(x)
    identity=norm(diff@b)+(rho*(1.+1./a)+lam)*norm(diff)+rho*(1.-a)/a*free
    gap=(before-after-identity).abs()
    old=norm(diff@p)
    return torch.stack((before,after,identity,gap,old,norm(y),norm(x),norm(diff),free))
