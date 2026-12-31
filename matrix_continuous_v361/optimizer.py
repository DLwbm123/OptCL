"""Continuous GPU optimizer. No domain/label input on the periodic path."""
from collections import defaultdict
import math
import torch
from matrix_split_v230.optimizer import SplitMetric, descent, soften
from matrix_path_response_v359.optimizer import compress, payload


def coefficients(e, base, widths, strength, match):
    """Per-matrix reductions inside and outside a padded orthonormal basis."""
    def shrink(a):
        return a/(1.+a)
    target=shrink(strength*e).sum(1)
    def trace(alpha):
        outside=shrink(alpha*base)
        inside=shrink(alpha[:,None]*(e+base[:,None]))
        # Padding contributes only the outside coefficient.
        return outside*widths+(inside-outside[:,None]).sum(1)
    alpha=torch.full_like(base,strength)
    if match:
        lo=torch.zeros_like(alpha)
        for _ in range(45):
            mid=(lo+alpha)*.5
            left=trace(mid)<target
            lo=torch.where(left,mid,lo)
            alpha=torch.where(left,alpha,mid)
        alpha=torch.where(target>0,alpha,torch.zeros_like(alpha))
    out=shrink(alpha*base)
    inc=shrink(alpha[:,None]*(e+base[:,None]))-out[:,None]
    return inc,out,alpha,(trace(alpha)-target).abs()/widths


def anchored(w,p,s):
    z=(w-s['anchor'])+p
    return p-(z*s['out']+((z@s['v'])*s['inc'])@s['v'].T)


class Continuous(SplitMetric):
    def __init__(self,params,*,rule,k=32,interval=20,every=10,strength=.1,**config):
        assert rule in ('none','low','full','matched','boundary')
        super().__init__(params,penalty=0.,**config)
        self.rule,self.k,self.interval,self.every,self.strength=rule,k,interval,every,strength
        self.params=self.param_groups[0]['params']
        self.matrices=[p for p in self.params if p.ndim>=2]
        self.tick=self.samples=self.changes=0
        self.history=rule!='none'
        self.stats=[]
        self.pending=None
        for p in self.params:
            self._prepare(p)

    @torch.no_grad()
    def _prepare(self,p):
        s=self.state[p]
        if 'audit' in s:return
        cfg=self.param_groups[0]
        s['scale']=(1+cfg['prior']*s['score']).reciprocal()
        s['audit']=p.new_zeros(7)
        if p.ndim<2:return
        w=p.flatten(1)
        s['m']=torch.zeros_like(w)
        if self.history:
            s.update(anchor=w.clone(),v=w.new_zeros(w.size(1),self.k),inc=w.new_zeros(self.k),
                     out=w.new_zeros(()),tail=w.new_zeros(()))

    def _sample(self):
        batches=defaultdict(list)
        for p in self.matrices:
            s=self.state[p]
            g=p.grad.flatten(1)
            z=torch.cat((s['sketch'],g),0) if 'sketch' in s else g
            batches[z.shape].append((s,z))
        for seq in batches.values():
            b,lost=compress(torch.stack([z for _,z in seq]),self.k)
            for i,(s,_) in enumerate(seq):
                s['sketch']=b[i]
                s['tail'].add_(lost[i])
        self.samples+=1

    def _refresh(self):
        matrices=self.matrices
        states=[self.state[p] for p in matrices]
        groups=defaultdict(list)
        for i,s in enumerate(states):
            groups[s['sketch'].shape].append(i)
        widths=states[0]['tail'].new_tensor([p.flatten(1).size(1) for p in matrices],dtype=torch.double)
        rows=widths.new_tensor([p.size(0) for p in matrices])
        tails=torch.stack([s['tail'] for s in states]).double()
        mass=torch.stack([s['sketch'].square().sum() for s in states]).double()+tails*widths
        scale=(rows*widths).sum()/mass.sum().clamp_min(1.e-30)/rows
        values=widths.new_zeros(len(states),self.k)
        for ids in groups.values():
            b=torch.stack([states[i]['sketch'] for i in ids]).double()
            e,u=torch.linalg.eigh(b@b.mT)
            e=e.clamp_min_(0.)
            keep=e>e.amax(1,keepdim=True)*1.e-7
            v=(b.mT@u)*(keep/e.clamp_min(1.e-60).sqrt()).unsqueeze(1)
            for j,i in enumerate(ids):
                states[i]['v'].zero_()[:,:v.size(2)].copy_(v[j])
                values[i,:e.size(1)].copy_(e[j]*keep[j])
        values.mul_(scale[:,None])
        iso=tails*scale if self.rule in ('full','matched') else torch.zeros_like(scale)
        add,out,alpha,err=coefficients(values,iso,widths,self.strength,self.rule=='matched')
        if self.rule!='boundary':
            self.reset_anchor()
        # graph reads these exact buffers at every step, including the first warm-up steps
        if self.changes:
            for i,s in enumerate(states):
                s['inc'].copy_(add[i])
                s['out'].copy_(out[i])
        else:
            self.pending=(add,out)
        reduction=out+add.sum(1)/widths
        vals=torch.stack([alpha.mean(),out.mean(),reduction.mean(),err.max(),mass.sum()]).tolist()
        if not all(map(math.isfinite,vals)) or (self.rule=='matched' and vals[3]>1.e-5):
            raise ArithmeticError('invalid filter')
        self.stats.append(dict(tick=self.tick,samples=self.samples,anchors=self.changes,
                               mean_alpha=vals[0],outside=vals[1],mean_reduction=vals[2],
                               low_gap=vals[3],mass=vals[4]))

    @torch.no_grad()
    def reset_anchor(self):
        for p in self.matrices:
            self.state[p]['anchor'].copy_(p.flatten(1))
        if self.pending is not None:
            add,out=self.pending
            for i,p in enumerate(self.matrices):
                self.state[p]['inc'].copy_(add[i])
                self.state[p]['out'].copy_(out[i])
            self.pending=None
        self.changes+=1

    @torch.no_grad()
    def step(self,closure=None,*,graph=False):
        if self.history and self.tick%self.every==0:
            self._sample()
        super().step(closure,graph=graph)
        self.tick+=1
        if self.history and self.tick%self.interval==0:
            self._refresh()

    def _kernel(self,active):
        for p,cfg in active:
            s=self.state[p]
            if p.ndim<2:
                p.add_(p.grad*s['scale'],alpha=-.6823278038280193*cfg['lr']*cfg['vector_factor'])
                continue
            g,w=p.grad.flatten(1),p.flatten(1)
            beta=cfg['beta']
            s['m'].lerp_(g,1.-beta)
            h=torch.lerp(g,s['m'],beta)
            amp=math.sqrt(g.numel())*cfg['rms']*(cfg['lr']/cfg['base'])
            prop=-amp*s['scale']*soften(h,cfg['iterations'])
            base,_=descent(prop,g,None)
            x=anchored(w,base,s) if self.history else base
            value=w+x
            delta=value-w
            work=-(delta*g).sum()
            s['audit'].add_(torch.stack([torch.ones_like(work),delta.square().sum(),
                     base.square().sum(),(x-base).square().sum(),work,(work<0).to(work),
                     (x-base).square().sum().gt(0).to(work)]))
            w.copy_(value)

    @torch.no_grad()
    def audit(self):
        vals=torch.stack([self.state[p]['audit'] for p in self.matrices]).double()
        if not torch.isfinite(vals).all() or not torch.all(vals[:,0]==self.tick):
            raise ArithmeticError("invalid step counts or parameter motion")
        totals=dict(zip(('count','motion_sq','base_sq','correction_sq','work','uphill','changed'),
                        vals.sum(0).tolist()))
        return dict(tick=self.tick,changes=self.changes,samples=self.samples,
                    totals=totals,history_bytes=sum(payload(self.state[p]) for p in self.params))
