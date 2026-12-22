"""Optimizer routing. Neither optimizer can see the text, pixels, labels or logits."""
import math
import torch
try:
    from matrix_evidence.optimizer import ContinualMatrix
except ModuleNotFoundError:
    from kernel import ContinualMatrix

def blocks(net):
    rest, proj, bias=[],[],[]
    for name,p in net.named_parameters():
        if not p.requires_grad:continue
        if name.startswith('mm_projector.'):
            (bias if p.ndim==1 else proj).append(p)
        else:
            assert '.lora_' in name
            rest.append(p)
    assert (len(rest),len(proj),len(bias))==(864,2,2)
    return rest,proj,bias

class Optimizers:
    def __init__(self,net,cfg,rule):
        self.cfg,self.rule=cfg,rule
        self.net=net
        self.rest,self.proj,self.bias=blocks(net)
        self.saved=None
        self.lrs=[cfg['lr'],cfg['projector_lr']]
        if rule=="history":
            self.opts=[ContinualMatrix(params,lr=lr,**dict(cfg["optimizer"],
                       rms=cfg["optimizer"]["rms"]*lr/cfg['lr']))
                       for lr,params in zip(self.lrs,[self.rest,self.proj+self.bias])]

    def start(self,k):
        if self.rule=="reference":
            from ref import FOGOForHF
            groups=[dict(params=ps,lr=lr,weight_decay=0.) for ps,lr in zip(
                [self.rest,[],self.proj,self.bias],
                [self.lrs[0],self.lrs[0],self.lrs[1],self.lrs[1]])]
            f=FOGOForHF(groups,lr=self.cfg['lr'],weight_decay=0.,min_fogo_dim=4)
            f.register_param_tags(self.net)
            if self.saved is not None:f.load_codebook_state_dict(self.saved)
            f.set_task(k+1)
            f.begin_task_snapshot()
            self.opts=[f]
        self.rates=[(group,group['lr']) for opt in self.opts for group in opt.param_groups]
        if self.rule=="history":
            self.rates=[(group,group['base']) for group,_ in self.rates]

    def step(self,j,n):
        warm=math.ceil(self.cfg['warmup']*n)
        ratio=(j/max(warm,1) if j<warm else .5*(1+math.cos(math.pi*(j-warm)/max(1,n-warm))))
        for group,lr in self.rates:group["lr"]=lr*ratio
        for opt in self.opts:opt.step()
        return ratio

    def finish(self):
        if self.rule=="reference":
            f=self.opts[0]
            f.freeze_task_centroids()
            self.saved=f.codebook_state_dict()
            self.opts=[]
            self.rates=[]
            count=sum(sum(g.centroids.shape[0] for g in cb.frozen_bank) for cb in f._codebooks.values())
            return dict(codebooks=len(f._codebooks),frozen=count)
        n=sum(opt.finish_task() for opt in self.opts)
        masses=[s['cumulative'] for opt in self.opts for s in opt.state.values() if 'cumulative' in s]
        return dict(bytes=n,matrices=len(masses),positive=sum(v>0 for v in masses),
                    mean_cumulative=sum(masses)/len(masses))
