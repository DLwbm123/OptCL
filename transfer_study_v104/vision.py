"""PyCIL-style current-row loss and three common readouts, without changing the controller."""
from copy import deepcopy
import torch
from torch.nn import functional as F
from response_optimizer.cifar import initialize,expand,epoch,score,capture,Sequence,strict,Images
from response_optimizer.readout import JointReadout
from response_optimizer.frame import carry


class ImagesStream:
    def __init__(self,cfg):
        self.data=Images("train")
        self.cfg=cfg

    def reset(self,order,seed):
        self.seq=Sequence(self.data,order)
        self.seed=seed
        self.classes=self.seq.classes
        self.model=initialize(seed)
        self.opt=None
        self.writable=tuple(p for name,p in self.model.named_parameters() if not name.startswith("fc."))
        assert sum(p.numel() for p in self.writable)==self.cfg["trainable"]
        self.unit=JointReadout(512,100,"cuda")
        self.history=deepcopy(self.unit)

    def start(self,stage):
        self.stage=stage
        self.k=10*stage
        expand(self.model,self.k,self.seed)
        self.old=[p[:self.k].detach().clone() for p in self.model.fc.parameters()]
        self.ids=self.seq.fit[stage]
        self.labels=self.seq.lut[self.data.y[self.ids]]
        self.panel_ids=torch.cat([self.ids[self.labels==c][:self.cfg["panel_per_class"]]
                                  for c in range(self.k,self.k+10)])
        self.opt=torch.optim.Adam(self.model.parameters(),lr=self.cfg["lr"])
        self.entry=capture(self.model,self.data,self.ids)[0]

    def observe(self):
        self.model.eval()
        value=0.
        for x,y in self.data.batches(self.panel_ids):
            with torch.autocast("cuda",dtype=torch.bfloat16):
                value=value+F.cross_entropy(self.model(x)[:,self.k:],self.seq.lut[y]-self.k,reduction="sum")
        return value/len(self.panel_ids)

    def epoch(self,ep):
        epoch(self.model,self.opt,self.seq,self.stage,self.seed,ep)
        self.opt.zero_grad(set_to_none=True)
        return self.seq.steps

    @torch.no_grad()
    def read(self):
        assert all(torch.equal(p[:self.k],o) for p,o in zip(self.model.fc.parameters(),self.old))
        f=capture(self.model,self.data,self.ids)[0]
        with strict():
            if self.stage:
                self.history=carry(self.history,self.entry,f,self.labels,True)[0]
            self.history.observe(f,self.labels,self.k+10)
            self.unit.observe(f,self.labels,self.k+10)
        del self.entry

    @torch.no_grad()
    def evaluate(self):
        f,z,y=self.seq.evaluate(self.model,self.stage)
        return dict(raw=score(z,y),unit=score(self.unit(f),y),within=score(self.history(f),y))

    @torch.no_grad()
    def counterfactual(self):
        _,z,y=self.seq.evaluate(self.model,self.stage)
        targets=score(z,y)
        for i,(s,t,row) in enumerate(zip(z.split(500),y.split(500),targets)):
            row["nll"]=float(F.cross_entropy(s,t))
            row["local_nll"]=float(F.cross_entropy(s[:,i*10:i*10+10],t-i*10))
        return targets
