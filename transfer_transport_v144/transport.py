"""Rotate only the displacement created by the current gradient, including its Adam tail."""
import math
from collections import defaultdict

import torch


def flat(ps):
    return torch.cat([p.detach().reshape(-1) for p in ps])


@torch.no_grad()
def set_flat(ps,values):
    for p,v in zip(ps,values.split([p.numel() for p in ps])):
        p.copy_(v.view_as(p))


def response(v,group,j,h):
    """Current and integrated positive multipliers on minus the updated first moment."""
    b1,b2=group["betas"]
    lr=group["lr"]
    root=v.sqrt()
    # Keep epsilon inside each finite-horizon denominator.
    def term(a):
        scale=math.sqrt((1-b2**(j+a))/b2**a)
        amount=lr*b1**a*scale/(1-b1**(j+a))
        return amount/(root+group["eps"]*scale)
    s=term(0)
    total=s
    for a in range(1,h+1):
        total=total+term(a)
    return s,total


class Planes:
    """Group equal matrix shapes. Rotations act separately on each member."""
    def __init__(self,ps,angle):
        self.c=math.cos(math.radians(angle))
        self.s=math.sin(math.radians(angle))
        self.shapes=[(len(p),p.numel()//len(p)) for p in ps]
        self.sizes=[p.numel() for p in ps]
        self.groups=defaultdict(list)
        for i,shape in enumerate(self.shapes):
            self.groups[shape].append(i)

    def change(self,u,g,h,transpose):
        inp=[x.split(self.sizes) for x in (u,g,h)]
        answers=[None]*len(self.shapes)
        active=[]
        count=0
        for shape,ids in self.groups.items():
            def pack(parts):
                z=torch.stack([parts[i] for i in ids]).view(len(ids),*shape)
                return z.transpose(1,2) if transpose else z
            t,guard,score=map(pack,inp)
            n=2*(t.shape[1]//2)
            a,b=t[:,:n:2],t[:,1:n:2]
            def variations(p):
                e,f=p[:,:n:2],p[:,1:n:2]
                even=(self.c-1)*(e*a+f*b).sum(-1)
                odd=self.s*(f*a-e*b).sum(-1)
                return even+odd,even-odd
            gp,gm=variations(guard)
            hp,hm=variations(score)
            hp=hp.masked_fill(gp>0,torch.inf)
            hm=hm.masked_fill(gm>0,torch.inf)
            p=(hp<0)&(hp<=hm)
            m=(hm<0)&(hm<hp)
            turn=p|m
            sine=(p.float()-m.float()).to(t.dtype).unsqueeze(-1)*self.s
            cm1=turn.to(t.dtype).unsqueeze(-1)*(self.c-1)
            d=torch.zeros_like(t)
            d[:,:n:2]=cm1*a-sine*b
            d[:,1:n:2]=cm1*b+sine*a
            if transpose:
                d=d.transpose(1,2)
            for i,q in zip(ids,d.unbind()):
                answers[i]=q.reshape(-1)
            count+=turn.numel()
            active.append(turn.sum())
        return torch.cat(answers),torch.stack(active).sum(),count


class History:
    """Diagnostic only. These accumulators never participate in an action."""
    def __init__(self,origin,beta):
        self.beta=beta
        self.forcing=torch.zeros_like(origin)
        self.direct=torch.zeros_like(origin)
        self.cumulative=torch.zeros_like(origin)
        self.unmodified=torch.zeros_like(origin)
        self.position=origin.clone()

    @torch.no_grad()
    def update(self,g,s,delta_w,delta_m):
        self.direct.add_(delta_w)
        self.forcing.mul_(self.beta).add_(delta_m)
        self.cumulative.addcmul_(s,self.forcing,value=-1.)
        self.unmodified.lerp_(g,1-self.beta)
        self.position.addcmul_(s,self.unmodified,value=-1.)

    @torch.no_grad()
    def observe(self,w,base,step):
        instant=self.direct.double()
        propagated=self.cumulative.double()
        current=w.double()
        actual=current-base
        numerical=(current-self.position)-propagated
        # The difference in gradients is measured relative to normal training.
        feedback=self.position.double()-base
        def norm(x):
            return float(x.norm())
        def cos(x,y):
            return float((x@y)/(x.norm()*y.norm()).clamp_min(1.e-30))
        return dict(step=step,immediate=norm(instant),total=norm(propagated),
                 gap=norm(actual),feedback=norm(feedback),rounding=norm(numerical),
                 immediate_cos=cos(instant,propagated),actual_cos=cos(actual,propagated),
                 feedback_cos=cos(feedback,propagated))


class Controller:
    def __init__(self,params,opt,arm,angle,h,history=None):
        self.ps=list(params)
        self.opt=opt
        self.group=opt.param_groups[0]
        assert len(opt.param_groups)==1 and self.group["weight_decay"]==0
        assert not self.group["amsgrad"] and not self.group["maximize"]
        assert all(p.dtype in (torch.float32,torch.float64) for p in self.ps)
        assert arm in ("joint","now","write","teacher")
        self.arm=arm
        self.h=0 if arm=="now" else h
        self.geom=Planes(self.ps,angle)
        self.anchor=flat(self.ps) if arm!="teacher" else None
        self.stats=[]
        self.history=history

    def slots(self,key):
        return [self.opt.state[p][key] for p in self.ps]

    @torch.no_grad()
    def begin(self,j):
        assert j==len(self.stats)+1
        if j==1:
            self.passive=0.
        else:
            b1,b2=self.group["betas"]
            m=flat(self.slots("exp_avg"))
            v=flat(self.slots("exp_avg_sq"))
            self.passive=-b1*m*response(b2*v,self.group,j,self.h)[1]

    @torch.no_grad()
    def apply(self,before,proxy,index):
        prev=before if torch.is_tensor(before) else flat(before)
        raw=flat(self.ps)
        g=flat([p.grad for p in self.ps])
        first=self.slots("exp_avg")
        m=flat(first)
        v=flat(self.slots("exp_avg_sq"))
        s,a=response(v,self.group,index,self.h)
        ratio=s/a
        j=-a*m-self.passive
        grad=flat(proxy) if self.arm=="teacher" else prev-self.anchor+self.passive
        d,active,count=self.geom.change(j,g*ratio,grad,index%2==0)
        # Both versioned writes use the same planned action. write omits its tail.
        corrected=raw+ratio*d
        new_m=m-d/a
        wdiff=corrected-raw
        mdiff=new_m-m
        realized=wdiff-(a-s)*mdiff
        linear=(g*wdiff).sum(dtype=torch.float64)
        nominal=(grad*d).sum(dtype=torch.float64)
        valid=(linear<=0)&(nominal<=0)&torch.isfinite(new_m).all()&torch.isfinite(corrected).all()
        set_flat(self.ps,torch.where(valid,corrected,raw))
        if self.arm!="write":
            set_flat(first,torch.where(valid,new_m,m))
        if self.history is not None:
            assert self.arm!="write"
            self.history.update(g,s,valid*wdiff,valid*mdiff)
        def norm2(x):
            return x.square().sum(dtype=torch.float64)
        # In write this is the planned full action, used only for a numerical check.
        row=torch.stack([valid.double(),linear,nominal,active.double(),linear.new_tensor(count),
            norm2(d),norm2(realized-d),norm2(wdiff),norm2(raw-prev),norm2(j),norm2(mdiff),
            norm2(m),norm2(j+d)-norm2(j)])
        self.stats.append(row)
        self.passive=None

    def finish(self):
        v=torch.stack(self.stats)
        ok=v[:,0]
        assert torch.isfinite(v).all() and (v[:,8]>0).all()
        assert (ok*v[:,1]<=0).all() and (ok*v[:,2]<=0).all()
        def ratio(a,b):
            return torch.sqrt((ok*v[:,a]).sum()/(ok*v[:,b]).sum().clamp_min(1.e-40))
        return dict(steps=len(v),changed=int(((v[:,7]>0)&ok.bool()).sum()),rejected=int((1-ok).sum()),
                    share=float((ok*v[:,3]).sum()/v[:,4].sum()),worst=float((ok*v[:,1]).max()),
                    new_change=float((ok*v[:,1]).sum()),score=float((ok*v[:,2]).sum()),
                    written_relative=float(ratio(7,8)),planned_relative=float(ratio(5,9)),
                    moment_relative=float(ratio(10,11)) if self.arm!="write" else 0.,
                    plan_rounding=float(ratio(6,5)),
                    norm_residual=float((v[:,12].abs()/v[:,9].clamp_min(1.e-40)).max()))
