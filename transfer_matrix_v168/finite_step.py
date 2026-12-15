"""Algebraic follow-up only. Not imported by the v168 training process."""
import torch


def transpose(x):
    return x.transpose(-1,-2)


def dot(a,b):
    return (a*b).sum((-1,-2),keepdim=True)


def energy(x):
    return dot(x,x)


def remove(x,c):
    return x-(x@c)@transpose(c)


def excess(d,b):
    """Residual from projecting d+b onto the ball of radius ||d||."""
    y=d+b
    norm=energy(y).sqrt()
    den=norm*(norm+energy(d).sqrt())
    growth=(2*dot(d,b)+energy(b)).clamp_min(0)
    return y*(growth/den.clamp_min(torch.finfo(y.dtype).tiny)).clamp_max(1)


def residual(x,v,l,d,f):
    """x: (m,n). Each state tensor has one leading exit index."""
    right=x@v
    left=transpose(l)@x-(transpose(l)@right)@transpose(v)
    origin=f-(transpose(l)@d)@transpose(v)
    r=excess(d,right)
    s=excess(origin,left)
    phi=.5*(energy(r)+energy(s)).mean()
    grad=(r@transpose(v)+l@remove(s,v)).mean(0)
    return phi,grad


def projected(t,g,c):
    """Project onto Z C = 0, <G,Z> = 0. An empty basis is allowed."""
    y,h=remove(t,c),remove(g,c)
    den=energy(h)
    tiny=torch.finfo(g.dtype).tiny
    parallel=h*(dot(h,y)/den.clamp_min(tiny))
    # Skip a numerically ambiguous normal when nonzero G lies almost in span(C).
    return torch.where(energy(g)==0,y,torch.where(den>1e-12*energy(g),y-parallel,0.))


def finite(x,g,v,l,d,f,c):
    if not len(v):
        return x
    _,t=residual(x,v,l,d,f)
    return x-projected(t,g,c)


def dense(x,v,l,drift):
    """Independent squared-distance objective used solely to check derivatives."""
    p=torch.eye(x.size(1),dtype=x.dtype,device=x.device)-v@transpose(v)
    a,b=drift@v,(drift+x)@v
    y,z=transpose(l)@drift@p,transpose(l)@(drift+x)@p
    norm=lambda u:torch.linalg.vector_norm(u,dim=(-1,-2))
    return .5*((norm(b)-norm(a)).relu().square()+(norm(z)-norm(y)).relu().square()).mean()


def checks():
    torch.manual_seed(786035)
    torch.set_num_threads(1)
    draw=lambda *s:torch.randn(*s,dtype=torch.float64)
    orth=lambda *s:torch.linalg.qr(draw(*s)).Q
    errors={key:0. for key in ("objective","derivative","descent_bound","work","current","norm_bound")}
    count=0
    changed=0
    def record(key,value):
        errors[key]=max(errors[key],float(value))
    for m,n,r in [(5,7,2),(8,8,3),(12,19,4),(17,40,8)]:
        for k in (1,3,9):
            for repeated in [False,True]:
                l=orth(k,m,r)
                v=orth(k,n,r)
                if repeated:
                    v=v[:1].expand_as(v)
                    l=l[:1].expand_as(l)
                for scale in (0.,.1,10.):
                    drift=scale*draw(k,m,n)
                    d=drift@v
                    f=transpose(l)@drift
                    for rank in (0,r,n):
                        c=orth(n,rank) if rank else draw(n,0)
                        x=draw(m,n)
                        g=-x+.2*draw(m,n)
                        if rank==n:
                            # Exercise the case with no admissible movement.
                            g=draw(m,n)
                        value,t=residual(x,v,l,d,f)
                        u=x.clone().requires_grad_()
                        truth=dense(u,v,l,drift)
                        deriv,=torch.autograd.grad(truth,u)
                        record("objective",(value-truth.detach()).abs()/(1+value))
                        record("derivative",(t-deriv).abs().max())
                        new=finite(x,g,v,l,d,f,c)
                        z=new-x
                        loss=dense(new,v,l,drift)
                        record("descent_bound",(loss-value+.5*energy(z)).clamp_min(0)/(1+value))
                        record("work",dot(g,z).abs()/(1+(energy(x)*energy(g)).sqrt()))
                        record("current",energy(z@c).sqrt()/(1+energy(x).sqrt()))
                        record("norm_bound",(energy(z)-2*value).clamp_min(0)/(1+value))
                        if energy(z).item()>1e-16:
                            changed+=1
                        count+=1
    assert changed>0 and max(errors.values())<1e-10
    return dict(checked=count,nonzero_corrections=changed,errors=errors)


def example():
    x=torch.eye(2,dtype=torch.float64)
    q=x[None,:,:1]
    d=q*0
    f=transpose(d)
    c=x[:,:0]
    y=finite(x,-x,q,q,d,f,c)
    assert torch.equal(y,torch.diag(x.new_tensor([.5,1.5])))
    return dict(old_diagonal=x.diag().tolist(),new_diagonal=y.diag().tolist(),
                before=float(residual(x,q,q,d,f)[0]),after=float(residual(y,q,q,d,f)[0]),
                old_work=float(dot(x,x).item()),new_work=float(dot(x,y).item()),
                old_norm_sq=float(energy(x).item()),new_norm_sq=float(energy(y).item()))


if __name__=="__main__":
    import json
    print(json.dumps(dict(device="cpu",training=False,**checks(),example=example()),indent=2))
