"""Retain projected matrix responses as their supporting directions change."""
from collections import defaultdict
import math
import torch
from matrix_split_v230.optimizer import SplitMetric, descent, soften
from matrix_path_response_v359.optimizer import compress, payload


def transfer(wv, u, old_q, new_q, gap, carry):
    target = wv @ u
    return target + gap @ (old_q.mT @ new_q) if carry else target


def constrained(w, p, g, q, target, reduction):
    # Inverse Hessian is I minus Q diag(reduction) Q^T.
    z = (w + p) @ q - target
    y = p - (z * reduction) @ q.T
    normal = g - ((g @ q) * reduction) @ q.T
    dual = (y * g).sum().clamp_min(0.) / (normal * g).sum().clamp_min(1.e-30)
    return y - dual * normal


def select(level, recent, all_axes):
    """The frozen historical basis precedes all measurements in recent."""
    denom = level.amax(-1,keepdim=True).clamp_min(1.e-30)
    if all_axes:
        rho = level / denom
        u = torch.eye(level.shape[-1],dtype=level.dtype,device=level.device).expand_as(recent)
    else:
        diff = (torch.diag_embed(level)-recent)/denom.unsqueeze(-1)
        rho, u = torch.linalg.eigh((diff + diff.mT)*.5)
    keep = rho > 1.e-7
    return rho * keep, u * keep.unsqueeze(-2)


class Retained(SplitMetric):
    fields = ("count","motion_sq","base_sq","correction_sq","work","uphill",
              "protected_sq","proposal_sq","projected_drift_sq")

    def __init__(self, params, *, rule, k=32, interval=20, every=10, strength=.1, **config):
        assert rule in ("all","select","carry")
        super().__init__(params,penalty=0.,**config)
        self.rule,self.k,self.interval,self.every,self.strength=rule,k,interval,every,strength
        self.tick=self.samples=0
        self.stats=[]
        self.groups=defaultdict(list)
        self.params=self.param_groups[0]['params']
        for p in self.params:
            self._prepare(p)
            if p.ndim>=2:
                self.groups[p.flatten(1).shape].append(p)

    @torch.no_grad()
    def _prepare(self,p):
        s=self.state[p]
        if 'audit' in s:return
        cfg=self.param_groups[0]
        s['scale']=(1+cfg['prior']*s['score']).reciprocal()
        s['audit']=p.new_zeros(len(self.fields))
        if p.ndim<2:return
        w=p.flatten(1)
        m,n=w.shape
        k=self.k
        # v and q have zero-padded, fixed buffers for CUDA graphs.
        s.update(m=torch.zeros_like(w),v=w.new_zeros(n,k),q=w.new_zeros(n,k),
                 level=w.new_zeros(k,dtype=torch.double),reduction=w.new_zeros(k),
                 recent=w.new_zeros(k,k),wv=w.new_zeros(m,k),gap=w.new_zeros(m,k),
                 target=w.new_zeros(m,k))

    def _sample(self):
        for params in self.groups.values():
            states=[self.state[p] for p in params]
            x=torch.stack([p.grad.flatten(1) for p in params])
            x=x/torch.linalg.vector_norm(x,dim=(1,2),keepdim=True).clamp_min(1.e-20)
            if 'sketch' in states[0]:
                x=torch.cat((torch.stack([s['sketch'] for s in states]),x),1)
            b,_=compress(x,self.k)
            for s,item in zip(states,b):
                s['sketch']=item
        self.samples+=1

    def _refresh(self):
        logs=[]
        for params in self.groups.values():
            states=[self.state[p] for p in params]
            def pack(key):
                return torch.stack([s[key] for s in states])
            level=pack('level')
            recent=pack('recent').double()/self.interval
            # The first window has an empty historical basis.
            recent=torch.where((level.amax(-1)>0)[:,None,None],recent,0.)
            rho,u=select(level,recent,self.rule=='all')
            old_q=pack('q')
            q=pack('v')@u.float()
            w=torch.stack([p.flatten(1) for p in params])
            target=transfer(pack('wv'),u.float(),old_q,q,pack('gap'),self.rule=='carry')
            gap=target-w@q
            reduction=(self.strength*rho)/(1+self.strength*rho)
            grams=q.mT@q
            diag=torch.diag_embed((rho>0).float())
            logs.append(torch.stack([(rho>0).sum(-1),rho.sum(-1),rho.amax(-1),
                        (grams-diag).abs().amax((1,2)),(old_q.mT@q).square().sum((1,2)),
                        gap.square().sum((1,2))],-1))
            # Refresh only after using the previous basis to measure current activity.
            b=pack('sketch').double()
            val,vec=torch.linalg.eigh(b@b.mT)
            val=val.clamp_min(0.)
            mask=val>val.amax(-1,keepdim=True)*1.e-7
            v=((b.mT@vec)*(mask/val.clamp_min(1.e-60).sqrt()).unsqueeze(1)).float()
            value=val*mask/self.samples
            wv=w@v
            for i,s in enumerate(states):
                s['level'].zero_()[:value.size(1)].copy_(value[i])
                s['v'].zero_()[:,:v.size(2)].copy_(v[i])
                s['wv'].zero_()[:,:v.size(2)].copy_(wv[i])
                s['gap'].copy_(gap[i])
                s['q'].copy_(q[i])
                s['target'].copy_(target[i])
                s['reduction'].copy_(reduction[i])
                s['recent'].zero_()
        a=torch.cat(logs)
        row=torch.stack([a[:,0].sum(),a[:,1].sum(),a[:,2].max(),
                         a[:,3].max(),a[:,4].sum(),a[:,5].sum()]).tolist()
        if not all(map(math.isfinite,row)) or row[2]>1.0001 or row[3]>1.e-3:
            raise ArithmeticError(('invalid modes',self.tick,row))
        self.stats.append(dict(tick=self.tick,rank=row[0],mass=row[1],top=row[2],
                              gram_error=row[3],overlap=row[4],gap_sq=row[5]))
        if self.tick==2*self.interval:
            assert self.audit()['totals']['correction_sq']<1.e-10

    @torch.no_grad()
    def step(self,closure=None,*,graph=False):
        if self.tick%self.every==0:self._sample()
        super().step(closure,graph=graph)
        self.tick+=1
        if self.tick%self.interval==0:self._refresh()

    def _kernel(self,active):
        for p,cfg in active:
            s=self.state[p]
            if p.ndim<2:
                p.add_(p.grad*s['scale'],alpha=-.6823278038280193*cfg['lr']*cfg['vector_factor'])
                continue
            g,w=p.grad.flatten(1),p.flatten(1)
            signal=g.square().sum()
            gv=g@s['v']
            s['recent'].add_((gv.T@gv)/signal.clamp_min(1.e-30))
            beta=cfg['beta']
            s['m'].lerp_(g,1.-beta)
            h=torch.lerp(g,s['m'],beta)
            radius=math.sqrt(g.numel())*cfg['rms']*(cfg['lr']/cfg['base'])
            prop=-radius*s['scale']*soften(h,cfg['iterations'])
            base,_=descent(prop,g,None)
            q=s['q']
            x=constrained(w,prop,g,q,s['target'],s['reduction'])
            x=torch.where(signal>0,x,0.) if cfg['lr']>0 else torch.zeros_like(x)
            value=w+x
            delta=value-w
            work=-(delta*g).sum()
            s['audit'].add_(torch.stack([torch.ones_like(work),delta.square().sum(),
                     base.square().sum(),(x-base).square().sum(),work,(work<0).to(work),
                     (prop@q).square().sum(),prop.square().sum(),
                     (value@q-s['target']).square().sum()]))
            w.copy_(value)

    @torch.no_grad()
    def audit(self):
        vals=torch.stack([self.state[p]['audit'] for p in self.params if p.ndim>=2]).double()
        if not torch.isfinite(vals).all() or not torch.all(vals[:,0]==self.tick):
            raise ArithmeticError('invalid update or count')
        totals=dict(zip(self.fields,vals.sum(0).tolist()))
        assert totals['protected_sq']<=totals['proposal_sq']*1.001
        return dict(tick=self.tick,changes=len(self.stats),samples=self.samples,
                    totals=totals,history_bytes=sum(payload(self.state[p]) for p in self.params))
