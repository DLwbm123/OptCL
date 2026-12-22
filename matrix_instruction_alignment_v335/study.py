"""Isolate projector initialization, reusing the entire short-pair training path."""
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import torch

here=Path(__file__).resolve().parent
previous=here.parent/"matrix_instruction_pair_v331"
sys.path[:0]=[str(here),str(here.parent),str(previous)]
cfg=json.loads((here/"plan.json").read_text())
os.environ.setdefault("ASSETS",str(previous/"assets"))
from matrix_instruction_pair_v331 import study as core


def check_plan():
    diff={"version","rules","jobs","max_bytes","planned_bytes","max_seconds"}
    assert all(cfg[key]==value for key,value in core.cfg.items() if key not in diff)
    assert cfg["frozen"] and cfg["source_run"]==core.cfg["version"]
    assert cfg["rules"]==core.cfg["rules"][::-1] and cfg["wrong_n"]==128
    assert cfg["zero_limit"]==64 and cfg["training"]==[2048,2048]


def load_projection(module):
    p=here/"assets"/"model.bin"
    assert p.stat().st_size==cfg["projector_bytes"]
    tensors=torch.load(p,map_location="cpu",weights_only=True)
    prefix="model.mm_projector."
    assert len(tensors)==4 and all(k.startswith(prefix) for k in tensors)
    state={k[len(prefix):]:v for k,v in tensors.items()}
    assert all(torch.isfinite(v).all() for v in state.values())
    module.load_state_dict(state,strict=True)
    assert all(p.requires_grad and p.dtype==torch.float32 for p in module.parameters())
    return {k:float(v.float().norm()) for k,v in state.items()}


def permute(items):
    subset=items[:cfg["wrong_n"]]
    images=[r["image"] for r in subset]
    for shift in range(1,len(images)):
        alt=images[shift:]+images[:shift]
        if all(u!=v for u,v in zip(images,alt,strict=True)):
            return [dict(r,image=im) for r,im in zip(subset,alt,strict=True)],shift
    raise ValueError("no feasible cyclic shift")


class Observe:
    """Intercept the generator output in RAM without changing trained scoring."""
    def __init__(self,net,tok,short=False):
        self.net=net
        self.tok=tok
        self.short=short
        self.lm=self
        self.embeddings=net.embeddings
        self.eval=net.eval
        self.text=[]
        self.limits=0

    def generate(self,**kwargs):
        if self.short:
            kwargs["max_new_tokens"]=cfg["zero_limit"]
        out=self.net.lm.generate(**kwargs)
        strings=self.tok.batch_decode(out.cpu(),skip_special_tokens=True)
        self.text.extend(t.strip().removesuffix("</s>").strip().upper() for t in strings)
        if out.shape[1]==kwargs["max_new_tokens"]:
            self.limits+=int(out.eq(self.tok.eos_token_id).logical_not().all(dim=1).sum())
        return out

    def extra(self,record):
        counts=Counter(self.text)
        record.update(empty=counts[''],unique=len(counts),most_frequent=max(counts.values()),
                      cap_without_eos=self.limits,limit=cfg['zero_limit'] if self.short else 1024)
        assert sum(counts.values())==record["n"]
        if self.short:
            # The shared evaluator counts 1024-length outputs. Use the actual zero-step cap.
            record.pop("at_limit")


def measure(net,proc,items,k,task,short=False):
    wrapper=Observe(net,proc.tokenizer,short)
    v=core.evaluate(wrapper,proc,items,k,task)
    wrapper.extra(v)
    print('score',k,task,v['correct'],v['n'],v['accuracy'],'empty',v['empty'],
          'mode',v['most_frequent'],'cap',v['cap_without_eos'],flush=True)
    if not short:
        other,shift=permute(items)
        counter=Observe(net,proc.tokenizer)
        w=core.evaluate(counter,proc,other,k,task)
        counter.extra(w)
        w.update(shift=shift,changed=sum(x!=y for x,y in zip(wrapper.text[:len(other)],counter.text,strict=True)))
        v["mismatch"]=w
        print("counter",k,task,v["bits"][:len(other)].count("1"),w["correct"],w["changed"],flush=True)
    return v


class Observed(core.Optimizers):
    """Only the trainer observes the squared distances between consecutive steps."""
    def start(self,k):
        super().start(k)
        self.rate_energy=0.
        self.movements=[]
        self.blocks=[self.rest,self.proj]
        self.tensors=self.rest+self.proj

    @torch.no_grad()
    def step(self,j,n):
        before=[p.detach().clone() for p in self.tensors]
        h=super().step(j,n)
        self.rate_energy+=h*h
        self.movements.append(torch.stack([(p-q).square().sum() for p,q in zip(self.tensors,before,strict=True)]))
        return h

    def finish(self):
        series=torch.stack(self.movements).double()
        assert torch.isfinite(series).all() and len(series)==64
        stats=super().finish()
        stats["motion"]={}
        for label,vecs,steps in zip(["adapter","projector"],self.blocks,series.split([864,2],dim=1),strict=True):
            count=sum(p.numel() for p in vecs)
            value=math.sqrt(float(steps.sum())/(count*self.rate_energy))
            stats["motion"][label]=dict(rms_per_unit_rate=value,nonzero_matrix_steps=int(steps.gt(0).sum()),
                                        step_energy=float(steps.sum()),n=count)
        return stats


def main():
    check_plan()
    i=int(os.environ["ROW"])
    rule=cfg["rules"][i]
    t0=time.monotonic()
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
    proc=core.Processor(core.assets,core.clip,cfg)
    print("loading",i)
    net=core.VisualQA(core.assets,core.clip,cfg).cuda()
    params=[p for p in net.parameters() if p.requires_grad]
    trainable=sum(p.numel() for p in params)
    total=sum(p.numel() for p in net.parameters())
    assert trainable==46_637_056 and total==7_088_560_128
    print("weights",i,trainable,total)
    result=dict(job=cfg["jobs"][i],rule=rule,seed=cfg["seed"],trainable=trainable,total=total,
                zero=[],tasks=[],evaluation=[])
    partial=here/"results"/f"partial-{i}.json"
    evalsets=[core.build(cfg,core.assets,k)[1] for k in range(2)]
    with torch.random.fork_rng(devices=[0]):
        for stage in (-2,-1):
            if stage==-1:
                result['loaded_norms']=load_projection(net.mm_projector)
                print('weights loaded',result['loaded_norms'])
            if i==0:
                for task,test in enumerate(evalsets):
                    print("zero",stage,task)
                    result['zero'].append(measure(net,proc,test,stage,task,True))
                    core.write(result,partial)
    opt=Observed(net,cfg,rule)
    for k in range(2):
        batches,valid=core.build(cfg,core.assets,k)
        assert valid==evalsets[k]
        opt.start(k)
        steps=core.teach(net,proc,opt,batches,params,k,t0)
        info=opt.finish()
        print("boundary",k,info,round(time.monotonic()-t0,1))
        result['tasks'].append(dict(task=k,train=steps,memory=info))
        del batches
        core.write(result,partial)
        with torch.random.fork_rng(devices=[0]):
            for task,test in enumerate(evalsets[:k+1]):
                v=measure(net,proc,test,k,task)
                result['evaluation'].append(v)
                core.write(result,partial)
    result.update(seconds=time.monotonic()-t0,peak_allocated=torch.cuda.max_memory_allocated(),
                  peak_reserved=torch.cuda.max_memory_reserved(),torch=torch.__version__)
    core.write(result,here/"results"/f"run-{i}.json")
    print("done",i,round(result['seconds'],2))


if __name__=="__main__":
    main()
