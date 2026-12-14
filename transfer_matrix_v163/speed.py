"""Single-stream execution audit. Keep gradient storage and all telemetry identical."""
import copy
import json
from pathlib import Path
import torch
import train as base
from matrix import Polynomial


class Replay(base.Step):
    def __init__(self,*args,graph=False,**kwargs):
        super().__init__(*args,**kwargs)
        self.use_graph=graph
        self.g=None

    def zero_grad(self):
        self.net.zero_grad(set_to_none=False)

    @torch.no_grad()
    def step(self):
        if len(self.rows)<5 or not self.use_graph:
            super().step()
            return
        if self.g is None:
            self.addresses=[p.grad.data_ptr() for p in self.net.parameters()]
            self.g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.g):
                super().step()
                self.slot=self.rows.pop()
        else:
            assert self.addresses==[p.grad.data_ptr() for p in self.net.parameters()]
        self.g.replay()
        self.rows.append(self.slot.clone())


def main():
    assert Path("train.exit").read_text().strip()=="0"
    cfg=base.cfg
    order,seed=cfg["pairs"][0]
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    base.poly=Polynomial("cuda",torch.float32,cfg["gamma"])
    inputs=base.Images("train")
    seq=base.Sequence(inputs,order)
    seq.fit[1]=base.ids2(seq)
    net=base.initialize(seed)
    base.expand(net,0,seed)
    opt=base.Step(net,0,"native",seed)
    base.run_phase(net,seq,0,opt,seed,"native",inputs)
    memory,info=base.boundary(net,seq,opt,seed)
    opt.zero_grad()
    del opt
    base.expand(net,10,seed)
    initial=copy.deepcopy(net.state_dict())
    saved=[]
    result=dict(order=order,seed=seed,steps=1530)
    for key in ["eager","replay"]:
        net.load_state_dict(initial)
        net.zero_grad(set_to_none=True)
        torch.manual_seed(seed+1)
        opt=Replay(net,1,"turn",seed,memory,graph=key=="replay")
        data=base.run_phase(net,seq,1,opt,seed,"timing",inputs)
        diag,_=opt.diagnostics()
        data["diagnostics"]=diag
        result[key]=data
        saved.append([[t.detach().cpu().clone() for t in net.state_dict().values()],
                      [s[2].cpu().clone() for s in opt.history], [torch.stack(opt.rows).cpu()]])
        del opt
    errs=[max((a-b).abs().max().item() for a,b in zip(g1,g2))
          for g1,g2 in zip(*saved)]
    x,y=result["eager"],result["replay"]
    same=all(a[k]==b[k] for a,b in zip(x["score"],y["score"]) for k in ["seen","within","cross"])
    result.update(errors=errs,score_match=same,accepted=bool(same and max(errs)<=2e-6),
                  time_ratio=x["seconds"]/y["seconds"],step_ratio=x["ms"]/y["ms"])
    base.write("speed.json",result)
    print("complete",order,result["accepted"],flush=True)


if __name__=="__main__":
    main()
