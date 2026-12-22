"""One recognition trajectory. Three controlled continuations on the same training batches."""
import json
import math
import os
from pathlib import Path
import sys
import time
import torch

here=Path(__file__).resolve().parent
sys.path[:0]=[str(here),str(here.parent)]
from matrix_instruction_fixed_v338 import study as fixed
from matrix_instruction_fixed_v338.study import core,aligned
from matrix_overlap_v339.optimizer import OverlapMatrix
from matrix_evidence.optimizer import ContinualMatrix
from stream_dev import partition
cfg=json.loads((here/"plan.json").read_text())


def validate():
    fixed.validate()
    allowed={"version","jobs","source_run","max_seconds","planned_bytes","penalties"}
    assert all(cfg[k]==v for k,v in fixed.cfg.items() if k not in allowed)
    assert cfg["branches"]==["fixed","allowance","off"]
    assert cfg["dev_count"]==1024 and cfg["exclude_training"]==[8192,2048]
    assert cfg["source_run"]==338 and cfg["dev_seed"]==340042


class Observed(aligned.Observed):
    def branch(self,backup,name):
        ctor=OverlapMatrix if name=="allowance" else ContinualMatrix
        self.opts=[ctor(ps,lr=lr,**dict(self.cfg["optimizer"],
                   rms=self.cfg["optimizer"]["rms"]*lr/self.cfg['lr']))
                   for lr,ps in zip(self.lrs,[self.rest,self.proj+self.bias],strict=True)]
        # restore replaces every tensor and initial-structure score of every parameter.
        fixed.restore(self.opts,backup.copy(),0. if name=="off" else 128.)
        assert all("previous" in q.state[p] for q in self.opts for p in q.param_groups[0]["params"])
        self.diagnostics=[]

    def step(self,j,n):
        h=super().step(j,n)
        if isinstance(self.opts[0],OverlapMatrix):
            assert all(len(q.last)==1 for q in self.opts)
            self.diagnostics.append(torch.cat([q.last[0] for q in self.opts]))
        return h

    def diagnostics_summary(self):
        stats=torch.stack(self.diagnostics).double()
        assert stats.shape==(64,866,8) and torch.isfinite(stats).all()
        rows={}
        for group,z in zip(("adapter","projector"),stats.split([864,2],dim=1),strict=True):
            p,s,d,work,write,bracket,solved,growth=z.unbind(2)
            rows[group]=dict(n=int(p.numel()),nonzero=int((p>0).sum()),
                solved_ratio=float((s.sum()/p.sum()).sqrt()),
                realized_ratio=float((d.sum()/p.sum()).sqrt()),
                max_work_before=float(solved.max()),max_work_after=float(work.max()),
                max_length_excess=float(growth.max()),max_width=float(bracket.max()),
                max_write=float(write.max()),energy_weighted_write=float(((p*write.square()).sum()/p.sum()).sqrt()))
        return rows


def check_stream(a,b):
    for j in [0,1]:
        for key in ("ce","aux","norm"):
            x,y=[m["train"][j][key] for m in (a,b)]
            assert math.isclose(x,y,rel_tol=.001,abs_tol=1.e-5),(j,key,x,y)
    assert a["groups"]==b["groups"]


def summary(opt):
    groups=[]
    count=0
    for q in opt.opts:
        group=q.param_groups[0]
        assert group["prior"]==80 and group["span"]==32
        ps=group["params"]
        scales=torch.stack([q.state[p]["scale"] for p in ps if p.ndim>=2])
        groups.append(dict(activation=group["_activation"],pressure=group["_pressure"],
                           minimum=float(scales.min()),maximum=float(scales.max()),rms=group["rms"]))
        count+=sum(q.state[p].get("coeffs") is not None for p in ps)
    return groups,count


def main():
    validate()
    assert int(os.environ["ROW"])==0
    start=time.monotonic()
    dev,sample=partition(cfg,core.assets)
    print("counts",sample)
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
    proc=core.Processor(core.assets,core.clip,cfg)
    print("loading",0)
    net=core.VisualQA(core.assets,core.clip,cfg).cuda()
    norms=aligned.load_projection(net.mm_projector)
    params=[p for p in net.parameters() if p.requires_grad]
    trainable=sum(p.numel() for p in params)
    total=sum(p.numel() for p in net.parameters())
    assert trainable==46_637_056 and total==7_088_560_128
    print("weights",trainable,total,norms)
    result=dict(job=cfg["jobs"][0],rule=cfg["rules"][0],seed=cfg["seed"],trainable=trainable,total=total,
                loaded_norms=norms,sample=sample,branches=[])
    partial=here/"results"/"partial-0.json"
    opt=Observed(net,cfg,"history")
    assert type(opt.opts[0]) is ContinualMatrix
    for j,name in enumerate(["first",*cfg["branches"]]):
        k=int(j>0)
        if k:
            opt.branch(snapshot,name)
        print("branch",j,name,round(time.monotonic()-start,2))
        arm=dict(task=k,branch=name,eval=[])
        result["branches"].append(arm)
        batches,_=core.build(cfg,core.assets,k)
        if k:
            # All continuations use deterministic reduction kernels at the shared fork.
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.deterministic=True
            torch.backends.cudnn.benchmark=False
        arm["deterministic"]=torch.are_deterministic_algorithms_enabled()
        opt.start(k)
        arm["train"]=core.teach(net,proc,opt,batches,params,k,start)
        del batches
        arm["groups"],arm["constrained"]=summary(opt)
        assert arm["constrained"]==[0,866,866,0][j]
        if j>=2:
            core.write(result,partial)
            check_stream(result["branches"][1],arm)
        if name=="allowance":
            arm["diagnostics"]=opt.diagnostics_summary()
            print("numerics",arm["diagnostics"])
        arm["memory"]=opt.finish()
        print("boundary",j,arm['constrained'],arm["memory"]["motion"],round(time.monotonic()-start,2))
        if j==0:
            snapshot=fixed.retain(opt.opts)
        core.write(result,partial)
        with torch.random.fork_rng(devices=[0]):
            for task,test in enumerate(dev[:k+1]):
                v=core.evaluate(net,proc,test,k,task)
                print("score",j,task,v["correct"],v["n"],v["accuracy"])
                arm["eval"].append(v)
                core.write(result,partial)
    result.update(seconds=time.monotonic()-start,peak_allocated=torch.cuda.max_memory_allocated(),
                  peak_reserved=torch.cuda.max_memory_reserved(),torch=torch.__version__)
    core.write(result,here/"results"/"run-0.json")
    print("done",0,round(result["seconds"],2))


if __name__=="__main__":
    main()
