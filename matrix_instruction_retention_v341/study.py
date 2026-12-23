"""A new paired seed with every recognition item measured both before and after location."""
import json
import os
from pathlib import Path
import sys
import time
import torch

here=Path(__file__).resolve().parent
sys.path[:0]=[str(here),str(here.parent)]
from matrix_instruction_retention_v341.sample import cfg,groups,validate
from matrix_instruction_coverage_v337.study import Observed,aligned,core


def setup():
    validate()
    aligned.check_plan()
    check=json.loads((here/"results"/"sample.json").read_text())
    assert check["same_evaluation_order"] and check["train_test"]==0
    assert check["test_images"]==3596
    # The shared teacher uses its module-level dictionary for the dropout seed.
    # Replace the in-memory dictionary only in this training process.
    core.cfg=dict(cfg)
    assert core.teach.__globals__["cfg"]["seed"]==cfg["seed"]


def main():
    setup()
    i=int(os.environ["ROW"])
    rule=cfg["rules"][i]
    t0=time.monotonic()
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
    proc=core.Processor(core.assets,core.clip,cfg)
    print("loading",i,rule==cfg["rules"][0])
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
    tests=[]
    for k in range(2):
        batches,sample,remainder=groups(core.assets,k)
        assert len(batches)*cfg['batch']==cfg['training'][k]
        tests.append((sample,remainder))
        opt.start(k)
        steps=core.teach(net,proc,opt,batches,params,k,t0)
        del batches
        info=opt.finish()
        result['tasks'].append(dict(task=k,train=steps,memory=info))
        print("boundary",k,info,round(time.monotonic()-t0,1))
        core.write(result,path)
        with torch.random.fork_rng(devices=[0]):
            for task,(items,_) in enumerate(tests):
                v=core.evaluate(net,proc,items,k,task)
                result["evaluation"].append(v)
                print('score',k,task,v['correct'],v['n'],v['accuracy'],round(time.monotonic()-t0,1))
                core.write(result,path)
            for task,(_,items) in enumerate(tests):
                print("remaining",task,len(items))
                v=core.evaluate(net,proc,items,k,task)
                if k==0:
                    result["first_extra"]=v
                else:
                    result["extra"].append(v)
                matched=result["evaluation"][k+task]
                assert matched["task"]==task and matched["stage"]==k
                count=v['correct']+matched['correct']
                n=v['n']+matched['n']
                assert n==cfg['full'][task]
                print('score full',k,task,count,n,100*count/n,round(time.monotonic()-t0,1))
                core.write(result,path)
    result.update(seconds=time.monotonic()-t0,peak_allocated=torch.cuda.max_memory_allocated(),
                  peak_reserved=torch.cuda.max_memory_reserved(),torch=torch.__version__)
    core.write(result,here/"results"/f"run-{i}.json")
    print("done",i,round(result["seconds"],2))


if __name__=="__main__":
    main()
