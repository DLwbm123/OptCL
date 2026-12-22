"""One longer recognition trajectory per optimizer, followed by full final scoring."""
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

here=Path(__file__).resolve().parent
sys.path[:0]=[str(here),str(here.parent)]
from matrix_instruction_coverage_v337.sample import remainder
from matrix_instruction_alignment_v335 import study as aligned
from matrix_instruction_alignment_v335.study import core
cfg=json.loads((here/"plan.json").read_text())


def validate():
    aligned.check_plan()
    allow={"version","rules","jobs","training","max_seconds","planned_bytes","source_run","zero_limit","wrong_n"}
    assert all(cfg[key]==x for key,x in aligned.cfg.items() if key not in allow)
    assert cfg["training"]==[8192,2048] and cfg["full"]==[6265,702]
    assert cfg["rules"]==core.cfg["rules"] and cfg["source_run"]==335
    sample=json.loads((here/"results"/"sample.json").read_text())
    assert sample["train_test"]==0
    for k,task in enumerate(sample["tasks"]):
        assert task["train"]==cfg["training"][k] and task["test"]==cfg["full"][k]


class Observed(aligned.Observed):
    def finish(self):
        series=torch.stack(self.movements).double()
        assert torch.isfinite(series).all() and len(series) in (256,64)
        stats=core.Optimizers.finish(self)
        stats["motion"]={}
        for label,vecs,steps in zip(["adapter","projector"],self.blocks,series.split([864,2],dim=1),strict=True):
            count=sum(p.numel() for p in vecs)
            value=math.sqrt(float(steps.sum())/(count*self.rate_energy))
            stats['motion'][label]=dict(rms_per_unit_rate=value,nonzero_matrix_steps=int(steps.gt(0).sum()),
                                        step_energy=float(steps.sum()),n=count)
        return stats


def main():
    validate()
    i=int(os.environ["ROW"])
    t0=time.monotonic()
    rule=cfg["rules"][i]
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
    proc=core.Processor(core.assets,core.clip,cfg)
    print("loading",i)
    net=core.VisualQA(core.assets,core.clip,cfg).cuda()
    norms=aligned.load_projection(net.mm_projector)
    params=[p for p in net.parameters() if p.requires_grad]
    trainable=sum(p.numel() for p in params)
    total=sum(p.numel() for p in net.parameters())
    assert trainable==46_637_056 and total==7_088_560_128
    print("weights",i,trainable,total,norms)
    opt=Observed(net,cfg,rule)
    result=dict(job=cfg["jobs"][i],rule=rule,seed=cfg["seed"],trainable=trainable,total=total,
                loaded_norms=norms,tasks=[],evaluation=[],extra=[])
    path=here/"results"/f"partial-{i}.json"
    evalsets=[]
    for k in range(2):
        batches,group=core.build(cfg,core.assets,k)
        assert len(batches)*cfg['batch']==cfg['training'][k]
        evalsets.append(group)
        opt.start(k)
        steps=core.teach(net,proc,opt,batches,params,k,t0)
        del batches
        info=opt.finish()
        result['tasks'].append(dict(task=k,train=steps,memory=info))
        print("boundary",k,info,round(time.monotonic()-t0,1))
        core.write(result,path)
        with torch.random.fork_rng(devices=[0]):
            for task,items in enumerate(evalsets):
                v=core.evaluate(net,proc,items,k,task)
                result["evaluation"].append(v)
                print('score',k,task,v['correct'],v['n'],v['accuracy'],round(time.monotonic()-t0,1))
                core.write(result,path)
    for task,group in enumerate(evalsets):
        items=remainder(cfg,core.assets,task,group)
        print("remaining",task,len(items))
        v=core.evaluate(net,proc,items,1,task)
        result['extra'].append(v)
        matched=result["evaluation"][1+task]
        count=v['correct']+matched['correct']
        n=v['n']+matched['n']
        assert n==cfg['full'][task]
        print('score full',task,count,n,100*count/n,round(time.monotonic()-t0,1))
        core.write(result,path)
    result.update(seconds=time.monotonic()-t0,peak_allocated=torch.cuda.max_memory_allocated(),
                  peak_reserved=torch.cuda.max_memory_reserved(),torch=torch.__version__)
    core.write(result,here/"results"/f"run-{i}.json")
    print("done",i,round(result["seconds"],2))


if __name__=="__main__":
    main()
