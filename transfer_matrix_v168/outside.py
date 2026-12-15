"""Control the accumulated movement not already measured by historical right bases."""
import torch
from history import AllExits,MultiStep,flat,cfg,norm,sq,dot,tr


def off(x,q):
    return x-(x@q)@tr(q)


def limit(g,x,offset,q,spec):
    """Use a Frobenius radius, with either radial or high-singular-value reduction."""
    u = off(x,q)
    d = off(offset,q)
    a = d+u
    raw = a if spec["rule"]=="radial" else (a@tr(a))@a
    # A second projection removes finite-precision residue along the stored directions.
    raw = off(raw,q)
    direction = raw/norm(raw).clamp_min(1e-28)
    l = dot(a,direction).clamp_min(0.)
    excess = (2*dot(d,u)+(1.-spec["tau"])*sq(u)).clamp_min(0.)
    discriminant = l.square()-excess
    first = excess/(l+discriminant.clamp_min(0.).sqrt()).clamp_min(1e-24)
    step = torch.minimum(first,l)
    norm_limit = 2*dot(u,direction).clamp_min(0.)
    work,cost = -dot(g,x),-dot(g,direction)
    bound = (1.-spec["floor"])*work.clamp_min(0.)/cost.clamp_min(1e-25)
    s = torch.minimum(step,norm_limit)
    s = torch.where(cost>0.,torch.minimum(s,bound),s)
    s = torch.where(work>0.,s,0.)
    change = s*direction
    moved = x-change
    if spec["rule"]=="matched":
        ratio = norm(u-change)/norm(u).clamp_min(1e-24)
        result = x+(ratio-1.)*u
    else:
        result = moved
    xx = sq(x)
    uu = sq(u)
    residual = (excess-2*s*l+s.square()).clamp_min(0.)
    work_error = torch.relu(spec["floor"]*work+dot(g,moved))/work.abs().clamp_min(1e-16)
    denom = norm(x).clamp_min(1e-18)
    cert = [norm((result-x)@q)/denom,(norm(result)-norm(moved)).abs()/denom,
            torch.relu(sq(moved)-xx)/(xx+1e-24),work_error]
    stats = [(excess>0.).float(),(s>0.).float(),(s<step).float(),excess,residual,
             xx,sq(result),sq(change),uu,work,-dot(g,result)]
    return result,torch.cat(stats+cert,-1)


class Envelope(AllExits):
    def __init__(self,net,bank,seed,stage,spec):
        super().__init__(net,bank,seed,stage)
        self.spec = spec
        self.offset = bank.offset
        self.q = []
        self.extra = []
        for v in bank.right[:-1]:
            q = torch.linalg.qr(v,mode="reduced").Q.contiguous()
            assert (norm(off(tr(v),q))/norm(v)).max()<1e-4
            self.q.append(q)
            self.extra.append(v.new_zeros((*v.shape[:-2],1,15),dtype=torch.float64))

    def constrain(self,i,g,x,weights,memory):
        x = super().constrain(i,g,x,weights,memory)
        if memory is None or self.q[i].size(-1)>=x.size(-1):
            return x
        result,info = limit(g,x,self.offset[i],self.q[i],self.spec)
        dest = self.extra[i]
        dest[...,:11].add_(info[...,:11])
        dest[...,11:].copy_(torch.maximum(dest[...,11:],info[...,11:].double()))
        return result

    def update(self,i,delta,memory):
        if memory is not None:
            self.offset[i].add_(delta)
        super().update(i,delta,memory)

    def check(self):
        data = torch.cat([q.reshape(-1,15) for q in self.extra])
        assert torch.isfinite(data).all()
        errors = data[:,11:].amax(0)
        assert errors.max()<1e-4,errors
        a,b,c,d,e,f,g,h,i,j,k = data[:,:11].sum(0).tolist()
        total=sum(t.size(0) for t in self.q if t.size(-1)<t.size(-2))*cfg["steps"][1]
        return dict(outside=dict(count=total,active=a/max(1,total),moved=b/max(1,total),capped=c/max(1,total),
                       excess=d,residual=e,proposed=f,final=g,change=h,uncovered=i,
                       work_before=j,work_after=k,span_error=float(errors[0]),
                       norm_error=float(errors[1]),increase_error=float(errors[2]),
                       floor_error=float(errors[3])))


class EnvelopeStep(MultiStep):
    def kernel(self):
        scale=self.rule.spec["aux"]
        if scale!=1:
            for p in self.vectors:
                p.grad.mul_(scale)
        return super().kernel()

    @torch.no_grad()
    def signatures(self):
        orig = super().signatures()
        for group,delta in zip(self.parts,self.rule.offset):
            orig.append(delta-torch.stack([flat(p) for p in group]))
        return orig

    def verify(self,initial):
        return {**super().verify(initial),**self.rule.check()}


def anchor(bank,stage,opt):
    if not stage:
        bank.offset = [torch.zeros_like(torch.stack([flat(p) for p in group])) for group in opt.parts]
    else:
        bank.offset = [d.mul_(stage/(stage+1)) for d in opt.rule.offset]
    assert all(torch.isfinite(t).all() for t in bank.offset)
    bank.nbytes += sum(t.element_size()*t.numel() for t in bank.offset)


def test_limits():
    torch.manual_seed(88109)
    errors=[]
    cases=0
    for shape,k in [((8,6,17),3),((8,10,20),17),((6,7,9),2)]:
        v=torch.randn(shape[0],shape[-1],k,dtype=torch.float64)
        q=torch.linalg.qr(v).Q
        for scale in [0.,.1,1.,10.]:
            for tau in (0.,.25,1.):
                x=torch.randn(*shape,dtype=q.dtype)
                g=-x+torch.randn_like(x)*.25
                b=torch.randn_like(x)*scale
                z=[]
                for rule in ("radial","spectral","matched"):
                    y,stats=limit(g,x,b,q,dict(rule=rule,tau=tau,floor=.25))
                    errors.extend([stats[...,11:].abs().max().item(),norm((x-y)@q).max().item()])
                    if rule!="matched":
                        assert (-dot(g,y)+1e-10>=-.25*dot(g,x)).all()
                        assert (sq(off(b+y,q))<=sq(off(b+x,q))+1e-9).all()
                    z.append(y)
                    cases+=shape[0]
                errors.append((norm(z[1])-norm(z[2])).abs().max().item())
    assert max(errors)<1e-9
    return dict(outside_cases=cases,outside_error=max(errors))
