"""Reconstruct the other directional coordinate from the low-rank exit state."""
import torch
from history import AllExits,MultiStep,cfg,flat,tr,sq,norm,dot
from outside import off


def unpack(y,t):
    # y=H S R^T, t=y^T (W-W_exit). Columns discarded on both sides.
    h,s,rt=torch.linalg.svd(y,full_matrices=False)
    keep=(s>1e-3*s[...,:1]) & (s>1e-25)
    left=h*keep.unsqueeze(-2)
    action=(rt@t)*(keep/s.clamp_min(1e-25)).unsqueeze(-1)
    # [exit, parallel, height, rank] and [exit, parallel, rank, width]
    return left.permute(1,2,0,3).flatten(-2),action.transpose(0,1).flatten(1,2),keep


def inverse(l):
    eye=torch.eye(l.size(-1),dtype=l.dtype,device=l.device)
    return tr(torch.linalg.solve(eye+tr(l)@l,tr(l))).contiguous()


def paired(g,x,q,l,d,h,rule,cap):
    projected=off(g,q)
    target=tr(l)@x
    if rule!="now":
        target=target+d
    excess=off(target,q)
    z0=-(h@excess)
    reduced=projected-h@(tr(l)@projected)
    den=dot(projected,reduced)
    z=z0-reduced*(dot(g,z0)/den.clamp_min(1e-23))
    valid=(den>1e-6*sq(g)) & (den>1e-23) & (norm(x)>1e-22)
    scale=cap*norm(x)
    rho=(scale/norm(z).clamp_min(1e-25)).clamp_max(1.)
    z=torch.where(valid,z*rho,0.)
    n=norm(x).clamp_min(1e-20)
    # A large component of the accumulated target can cancel under the
    # right projector. Reorthogonalize a failing write before it is applied.
    # For the length control, only the rescaled direction is ever written.
    if rule!="side_length":
        redo=norm(z@q)>=1e-4*n
        z2=off(z,q)
        z2=z2-reduced*(dot(g,z2)/den.clamp_min(1e-23))
        z2=z2*(scale/norm(z2).clamp_min(1e-25)).clamp_max(1.)
        z=torch.where(redo & valid,z2,z)
    trial=x+z
    if rule=="side_length":
        u=off(x,q)
        factor=norm(u+z)/norm(u).clamp_min(1e-22)
        shift=u*(factor-1.)
    else:
        shift=z
    local=sq(excess)
    trial_left=sq(excess+tr(l)@z)
    actual_left=sq(excess+tr(l)@shift)
    total=sq(x)
    errors=[norm(shift@q)/n,dot(g,z).abs()/dot(g,x).abs().clamp_min(1e-16),
            (norm(x+shift)-norm(trial)).abs()/n,torch.relu(trial_left+sq(z)-local)/(local+1e-15)]
    values=[total,sq(trial),sq(z),local,trial_left,actual_left,
            (rho<1.).float(),-dot(g,x),-dot(g,x+shift)]
    return x+shift,torch.cat(values+errors,-1)


class Bilateral(AllExits):
    def __init__(self,net,bank,seed,stage,spec):
        super().__init__(net,bank,seed,stage)
        self.spec=spec
        self.views=[]
        self.sums=[]
        self.used=[]
        for record,v in zip(bank.left,bank.right[:-1]):
            _,y,t,_,_=record
            l,d,mask=unpack(y,t)
            q=torch.linalg.qr(v,mode="reduced").Q.contiguous()
            assert (norm(off(tr(v),q))/norm(v)).max()<1e-4
            self.views.append((q,l,d,inverse(l)))
            self.sums.append(v.new_zeros((*v.shape[:-2],1,13),dtype=torch.float64))
            self.used.append((mask.sum().item(),mask.numel()))

    def constrain(self,i,g,x,weights,memory):
        x=super().constrain(i,g,x,weights,memory)
        if memory is None or self.views[i][0].size(-1)>=x.size(-1):
            return x
        z,info=paired(g,x,*self.views[i],self.spec["rule"],cfg["cap"])
        dst=self.sums[i]
        dst[...,:9].add_(info[...,:9])
        dst[...,9:].copy_(torch.maximum(dst[...,9:],info[...,9:].double()))
        return z

    def update(self,i,delta,memory):
        if memory is not None:
            _,l,d,_=self.views[i]
            d.add_(tr(l)@delta)
        super().update(i,delta,memory)

    def check(self):
        rows=torch.cat([a.reshape(-1,13) for a in self.sums])
        assert torch.isfinite(rows).all()
        err=rows[:,9:].amax(0)
        assert err.max()<1e-4,err
        a,b,c,j,m,r,h,w,w1=rows[:,:9].sum(0).tolist()
        keep,total=map(sum,zip(*self.used))
        return dict(side=dict(kept=keep,possible=total,xx=a,zz=b,change=c,before=j,
                         proposed=m,actual=r,capped=h,work=w,final_work=w1,
                         span_error=float(err[0]),slope_error=float(err[1]),
                         matching_error=float(err[2]),objective_error=float(err[3])))


class BilateralStep(MultiStep):
    def kernel(self):
        scale=self.rule.spec["aux"]
        if scale!=1:
            for p in self.vectors:
                p.grad.mul_(scale)
        return super().kernel()

    @torch.no_grad()
    def signatures(self):
        orig=super().signatures()
        for group,(_,l,d,_) in zip(self.parts,self.rule.views):
            orig.append(d-tr(l)@torch.stack([flat(p) for p in group]))
        return orig

    def verify(self,initial):
        return {**super().verify(initial),**self.rule.check()}


def test_pair():
    torch.manual_seed(718221)
    err=[]
    for k in [1,3,9]:
        m,n,b,r=8,16,3,3
        draw=lambda *shape: torch.randn(*shape,dtype=torch.float64)
        y=draw(k,b,m,r)
        y[0,...,2]=y[0,...,0]
        e=draw(k,b,m,n)
        t=tr(y)@e
        l,d,mask=unpack(y,t)
        ref=tr(l.reshape(b,m,k,r).permute(2,0,1,3))@e
        err.append((ref.transpose(0,1).flatten(1,2)-d).abs().max().item())
        h=inverse(l)
        x=draw(b,m,n)
        g=-x+.1*draw(b,m,n)
        frame=torch.linalg.qr(draw(b,n,n)).Q
        q,p=frame[...,:5],frame[...,5:]
        z,s=paired(g,x,q,l,d,h,"side",1e4)
        delta=z-x
        # Dense equality-constrained minimizer in the free coordinates.
        eye=torch.eye(m,dtype=x.dtype)
        full=eye+l@tr(l)
        v=-l@((d+tr(l)@x)@p)
        a=torch.linalg.solve(full,v)
        b1=torch.linalg.solve(full,g@p)
        expected=(a-b1*(dot(g@p,a)/dot(g@p,b1)))@tr(p)
        err.extend([(expected-delta).abs().max().item(),s[...,9:].abs().max().item()])
        ab,_=paired(g,x,q,l,d,h,"side",.35)
        az,_=paired(g,x,q,l,d,h,"side_length",.35)
        err.append((norm(ab)-norm(az)).abs().max().item())
    assert max(err)<1e-9
    return dict(two_side_error=max(err))
