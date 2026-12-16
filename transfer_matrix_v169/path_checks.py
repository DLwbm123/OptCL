"""Independent dense cross-term and derivative checks, including cancellation."""
import torch
import coherence


def validate():
    gen=torch.Generator().manual_seed(110912)
    def sample(*s):
        return torch.randn(*s,generator=gen,dtype=torch.float64)
    orth=lambda *s:torch.linalg.qr(sample(*s)).Q
    flat=lambda x:x.square().sum((-1,-2),keepdim=True)
    errors=[]
    for k,m,n,r in [(1,7,14,6),(3,10,20,8),(9,12,16,4)]:
        v=orth(k,2,n,r)
        l=orth(k,2,m,r)
        c=orth(2,n,r)
        p=torch.eye(n,dtype=torch.float64)-v@v.mT
        q=torch.eye(n,dtype=torch.float64)-c@c.mT
        g=sample(2,m,n)
        x=-g+.45*sample(2,m,n)
        def full(w):
            return l.mT@w@p,w@v
        h0=sample(2,m,n)
        for trajectory in [[h0,-h0],[h0],[h0]*5,[3*h0]*8,[sample(2,m,n) for _ in range(8)]]:
            S=sum(trajectory)
            H,D=full(S)
            F=l.mT@S
            B=torch.zeros(k,2,1,2,dtype=x.dtype)
            for delta in trajectory:
                coherence.add_actual(delta,l,v,B)
            left,right=zip(*(full(z) for z in trajectory))
            BL,BR=[sum(flat(b) for b in arr) for arr in (left,right)]
            errors.append((B-torch.cat([BL,BR],-1)).abs().max().item())
            def penalty(y):
                terms=[]
                for h,z,b in zip([H,D],full(y),[BL,BR]):
                    # Form the new cross sum directly instead of using its affine expansion.
                    t=(flat(h+z)-b-flat(z))/(2*flat(h).sqrt().clamp_min(1e-15))
                    terms.append(torch.where(flat(h)>1e-30,t.relu().square(),0.))
                return sum(terms).mean(0)
            w=x.clone().requires_grad_()
            grad=torch.autograd.grad(.5*penalty(w).sum(),w)[0]
            u,normal=grad@q,g@q
            tangent=u-normal*(u*normal).sum((-1,-2),keepdim=True)/flat(normal)
            z=-tangent*torch.minimum(torch.full_like(flat(x),.5),.35*flat(x).sqrt()/flat(tangent).sqrt().clamp_min(1e-30))
            for matched in (False,True):
                y,obs,_=coherence.solve(x,g,c,l,F,v,D,B,.35,matched)
                expected=x*(flat(x+z)/flat(x)).sqrt() if matched else x+z
                errors.extend([(y-expected).abs().max().item(),obs[...,9:].abs().max().item(),
                               (obs[...,4:5]-penalty(y)).abs().max().item()])
    assert max(errors)<1e-8,max(errors)
    return max(errors)


def prepare(bank):
    bank.sums=[u[0].new_zeros((bank.tasks,u[0].size(1),1,2)) for u in bank.left]
    return bank
