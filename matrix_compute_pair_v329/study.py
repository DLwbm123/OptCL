"""Interleaved device-resident computation, synthetic inputs, no learning claim."""
from pathlib import Path
import os
import sys
import time
import json
import math
import copy
import torch
import torch.nn.functional as F
here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root))
sys.path.insert(0,str(root/"visual_benchmark_v170/source/class_il_cifar10"))
from models import get_resnet18_CIFAR10
from matrix_transfer_context_v265.optimizer import AdaptiveMetric
from matrix_affine_chart_v306.optimizer import AffineChart
if (here/"kernel.py").exists():
    from kernel import ContinualMatrix
else:
    from matrix_evidence.optimizer import ContinualMatrix

cfg=json.loads((here/"plan.json").read_text())
sync=torch.cuda.synchronize
mem=torch.cuda.memory_allocated


def state_bytes(opt):
    seen=set()
    def count(x):
        if isinstance(x,torch.Tensor):
            s=x.untyped_storage()
            key=str(s.device),s.data_ptr()
            if key in seen:
                return 0
            seen.add(key)
            return s.nbytes()
        if isinstance(x,dict):
            return sum(count(t) for t in x.values())
        if isinstance(x,(tuple,list)):
            return sum(count(t) for t in x)
        return 0
    return count(opt.state)


def optimizer(name,net):
    if name=="adam":
        return torch.optim.Adam(net.parameters())
    if name=="fused":
        return torch.optim.Adam(net.parameters(),fused=True)
    if name=="single":
        return ContinualMatrix(net.parameters(),lr=.1,condition=True,coefficient=.5)
    cls={"joint":AffineChart,"history":AdaptiveMetric}[name]
    return cls(net.parameters(),lr=.1,**cfg["parameters"])


def window(fn,count):
    start=torch.cuda.Event(enable_timing=True)
    end=torch.cuda.Event(enable_timing=True)
    sync()
    base=mem()
    torch.cuda.reset_peak_memory_stats()
    clock=time.perf_counter()
    start.record()
    for j in range(count):
        fn(j)
    end.record()
    sync()
    return dict(wall=1000*(time.perf_counter()-clock)/count,cuda=start.elapsed_time(end)/count,
                extra=torch.cuda.max_memory_allocated()-base,change=mem()-base)


class Run:
    def __init__(self,name,base):
        self.name=name
        self.net=copy.deepcopy(base).train()
        self.op=optimizer(name,self.net)
        self.graph=name in ("history","joint")
        self.record={}

    def move(self,_):
        if self.graph:
            self.op.step(graph=True)
        else:
            self.op.step()

    def one(self,j,pre=False):
        x,y,rx,ry,target=pool[j%len(pool)]
        self.op.zero_grad(set_to_none=False)
        score=self.net(x)
        loss=F.cross_entropy(score,y if pre else y+2)
        if not pre:
            other=self.net(rx)
            loss=loss+.1*F.mse_loss(other,target/2.)+.5*F.cross_entropy(other,ry)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.backbone.parameters(),2.).item()
        torch.nn.utils.clip_grad_norm_(self.net.head.parameters(),6.).item()
        self.move(j)

    def boundary(self):
        self.record["first_state"]=state_bytes(self.op)
        sync()
        start=time.perf_counter()
        if self.name in ("single","history","joint"):
            info=self.op.finish_task()
            if self.graph:
                assert info["steps"]==info["min_steps"]==cfg["warm"]
                self.record["activation"]=info["context"]
                self.record["accepted"]=sum(x[-2] for x in info.get("fit",[]))
                self.record["historical_norm_sq"]=sum(x[-1]+x[-2] for x in info["prior_stats"])
        sync()
        self.record["boundary_ms"]=(time.perf_counter()-start)*1000.
        self.record["inter_state"]=state_bytes(self.op)
        # Research training rebuilds the optimizer from a saved state at every boundary.
        if self.graph:
            start=time.perf_counter()
            op=optimizer(self.name,self.net)
            op.load_state_dict(self.op.state_dict())
            self.op=op
            sync()
            self.record["rebuild_ms"]=(time.perf_counter()-start)*1000.

    def check(self,expected):
        assert all(torch.isfinite(p).all() for p in self.net.parameters())
        if self.graph:
            assert self.op._graph is not None
            values=self.op.finish_task()
            assert values["steps"]==values["min_steps"]==expected
            self.record["chart_steps"]=sum(line[1] for line in values.get("chart",[]))
        elif self.name=="single":
            assert all(s["count"]==expected for s in self.op.state.values())
        else:
            assert all(int(s["step"])==expected+cfg["warm"] for s in self.op.state.values())


def main():
    global pool
    assert torch.cuda.device_count()==1 and int(os.environ["DEVICE"])==7
    assert str(torch.cuda.get_device_properties(0).uuid).lower()==os.environ["CUDA_VISIBLE_DEVICES"].removeprefix("GPU-").lower()
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    base=get_resnet18_CIFAR10().cuda()
    density=sum(p.numel() for p in base.parameters())
    weights=[list(p.flatten(1).shape) for p in base.parameters() if p.ndim>=2]
    assert len(weights)==22
    result=dict(job=cfg["jobs"][0],rule=cfg["rules"][0],gpu=7,device=torch.cuda.get_device_name(),
                version=cfg["version"],torch=torch.__version__,cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(),tf32=torch.backends.cudnn.allow_tf32,
                numel=density,shapes=weights,windows=[],records={})
    n,m=cfg["batch"],cfg["replay"]
    pool=[(torch.randn(n,3,32,32,device="cuda"),torch.arange(n,device="cuda")%2,
           torch.randn(m,3,32,32,device="cuda"),torch.arange(m,device="cuda")%2,
           torch.randn(m,10,device="cuda")) for j in range(8)]
    tasks=[Run(k,base) for k in cfg["arms"]]
    for i,obj in enumerate(tasks):
        print("warm",i,time.time())
        obj.record["premise"]=window(lambda j:obj.one(j,True),cfg["warm"])
        obj.boundary()
        obj.record["second_start"]=window(obj.one,cfg["second_warm"])
        obj.record["state"]=state_bytes(obj.op)
        print("ready",i,obj.record["state"],obj.record["inter_state"],time.time())
    size=len(tasks)
    for mode in ("full","isolated"):
        for b in range(2*size):
            order=[(i+b)%size for i in range(size)]
            if b>=size:
                order.reverse()
            for loc,i in enumerate(order):
                obj=tasks[i]
                fn=obj.one if mode=="full" else obj.move
                d=window(fn,cfg[mode])
                result["windows"].append(dict(arm=obj.name,mode=mode,block=b,position=loc,**d))
            print("round",mode,b,[round(x["wall"],3) for x in result["windows"][-size:]],time.time())
    for obj in tasks:
        obj.check(cfg["second_warm"]+2*size*(cfg["full"]+cfg["isolated"]))
        result["records"][obj.name]=obj.record
    out=here/"results/run-0.json"
    assert not out.exists()
    tmp=out.with_suffix(".part")
    tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
    tmp.replace(out)
    print("done",time.time())


if __name__=="__main__":
    if os.getenv("JOB")=="run":
        main()
    else:
        model=get_resnet18_CIFAR10()
        for name in cfg["arms"]:
            optimizer(name,model)
        print(len(cfg["arms"]),sum(p.numel() for p in model.parameters()))
