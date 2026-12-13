"""Track the direct weight and first-moment components along the observed gradient path."""
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path("../transfer_transport_v144").resolve()))
from transport import Controller,response,flat,set_flat


class Ledger:
    def __init__(self,matrices,opt):
        self.params=list(matrices)
        self.group=opt.param_groups[0]
        self.opt=opt
        self.p=torch.zeros_like(flat(self.params))
        self.r=torch.zeros_like(self.p)
        self.b=self.group["betas"][0]
        self.n=0

    @torch.no_grad()
    def update(self,g,s,delta_w,delta_m):
        # The already executed weight change is observed, not estimated from e.
        self.p.mul_(self.b)
        self.r.addcmul_(s,self.p,value=-1.).add_(delta_w)
        self.p.add_(delta_m)
        self.n+=1

    @torch.no_grad()
    def coast(self,j):
        v=flat([self.opt.state[p]["exp_avg_sq"] for p in self.params])
        s=response(v,self.group,j,0)[0]
        self.p.mul_(self.b)
        self.r.addcmul_(s,self.p,value=-1.)
        self.n+=1

    @torch.no_grad()
    def intervene(self,with_moment):
        set_flat(self.params,flat(self.params)-self.r)
        self.r.zero_()
        if with_moment:
            first=[self.opt.state[p]["exp_avg"] for p in self.params]
            set_flat(first,flat(first)-self.p)
            self.p.zero_()

    @torch.no_grad()
    def compare(self,fn):
        live=flat(self.params)
        a=fn()
        try:
            set_flat(self.params,live-self.r)
            b=fn()
        finally:
            set_flat(self.params,live)
        return a,b
