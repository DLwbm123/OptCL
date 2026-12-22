"""Turn off the matrix history penalty from the exact fixed A boundary."""
import json
import math
import os
import sys
import time
from pathlib import Path
import torch

here=Path(__file__).resolve().parent
source=here.parent/"matrix_instruction_alignment_v335"
sys.path[:0]=[str(here),str(here.parent),str(source)]
from matrix_instruction_alignment_v335 import study as aligned
from matrix_instruction_alignment_v335.study import core
cfg=json.loads((here/"plan.json").read_text())


def validate():
    aligned.check_plan()
    allowed={"version","rules","jobs","devices","optimizer","source_run","planned_bytes","max_seconds"}
    assert all(cfg[k]==v for k,v in aligned.cfg.items() if k not in allowed)
    assert cfg["optimizer"]==aligned.cfg["optimizer"]==dict(condition=True,coefficient=.5,rms=.00035)
    assert cfg["frozen"] and cfg["penalties"]==[128,0] and cfg["source_run"]==335


def retain(opts):
    snapshot={}
    for opt in opts:
        group,=opt.param_groups
        assert group["prior"]==80 and "_activation" not in group and group["penalty"]==128
        for p in group["params"]:
            st=opt.state[p]
            assert p.grad is None and st["previous"] and "m" not in st
            assert p.ndim<2 or ("left" in st and "right" in st)
            snapshot[p]=(p.detach().to("cpu",copy=True),
                         {k:t.detach().to("cpu",copy=True) if torch.is_tensor(t) else t for k,t in st.items()})
    return snapshot


@torch.no_grad()
def restore(opts,snapshot,penalty):
    for opt in opts:
        group,=opt.param_groups
        assert "_activation" not in group
        group["penalty"]=penalty
        for p in group["params"]:
            weights,state=snapshot.pop(p)
            p.copy_(weights)
            assert p.grad is None
            opt.state[p]={k:v.to(p.device) if torch.is_tensor(v) else v for k,v in state.items()}
    assert not snapshot


def check_pair(a,b):
    assert a["penalty"]==128 and b["penalty"]==0
    for j in [0,1]:
        for key in ("ce","aux","norm"):
            x,y=[m["train"][j][key] for m in (a,b)]
            assert math.isclose(x,y,rel_tol=.001,abs_tol=.00001),(j,key,x,y)


def main():
    validate()
    assert int(os.environ["ROW"])==0
    start=time.monotonic()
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
                loaded_norms=norms,branches=[])
    partial=here/"results"/"partial-0.json"
    opt=aligned.Observed(net,cfg,"history")
    for j,penalty in enumerate([128,*cfg["penalties"]]):
        k=int(j>0)
        if j==2:
            restore(opt.opts,snapshot,penalty)
        assert all(q.param_groups[0]["penalty"]==penalty for q in opt.opts)
        print("branch",j,penalty,round(time.monotonic()-start,2))
        arm=dict(task=k,penalty=penalty,eval=[])
        result['branches'].append(arm)
        batches,ev=core.build(cfg,core.assets,k)
        if k==0:
            old=ev
        if k:
            # All continuations use deterministic reduction kernels at the shared fork.
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.deterministic=True
            torch.backends.cudnn.benchmark=False
        arm["deterministic"]=torch.are_deterministic_algorithms_enabled()
        opt.start(k)
        arm["train"]=core.teach(net,proc,opt,batches,params,k,start)
        del batches
        arm["groups"]=[]
        for q in opt.opts:
            group=q.param_groups[0]
            assert group["prior"]==80 and group["span"]==32
            if k:
                assert all("total" not in q.state[p] for p in group["params"])
            scales=torch.stack([q.state[p]["scale"] for p in group["params"] if p.ndim>=2])
            arm["groups"].append(dict(activation=group["_activation"],pressure=group["_pressure"],
                                      minimum=float(scales.min()),median=float(scales.median()),maximum=float(scales.max()),
                                      rms=group["rms"]))
            used=sum(q.state[p].get('coeffs') is not None for p in group['params'])
            expected=sum(p.ndim>=2 for p in group['params']) if j==1 else 0
            assert used==expected
            arm["constrained"]=arm.get("constrained",0)+used
        arm["memory"]=opt.finish()
        print("boundary",j,arm['constrained'],arm["memory"]["motion"],round(time.monotonic()-start,2))
        if j==0:
            snapshot=retain(opt.opts)
        if j==2:
            core.write(result,partial)
            assert arm["groups"]==result["branches"][1]["groups"]
            check_pair(*result["branches"][1:])
        core.write(result,partial)
        with torch.random.fork_rng(devices=[0]):
            for task,test in enumerate([old,ev] if k else [old]):
                v=aligned.measure(net,proc,test,k,task)
                arm['eval'].append(v)
                core.write(result,partial)
    result.update(seconds=time.monotonic()-start,peak_allocated=torch.cuda.max_memory_allocated(),
                  peak_reserved=torch.cuda.max_memory_reserved(),torch=torch.__version__)
    core.write(result,here/"results"/"run-0.json")
    print("done",0,round(result["seconds"],2))


if __name__=="__main__":
    main()
