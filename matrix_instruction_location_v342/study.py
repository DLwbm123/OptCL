"""One recognition checkpoint per optimizer. Restore it for both location schedules."""
import copy
import json
import math
import os
from pathlib import Path
import sys
import time

import torch

here=Path(__file__).resolve().parent
sys.path[:0]=[str(here),str(here.parent)]
from matrix_instruction_location_v342.sample import cfg,groups,validate
from matrix_instruction_coverage_v337.study import aligned,core
from matrix_instruction_fixed_v338.study import retain,restore


class Observed(aligned.Observed):
    def finish(self):
        series=torch.stack(self.movements).double()
        assert torch.isfinite(series).all() and len(series) in (256,64,421)
        stats=core.Optimizers.finish(self)
        stats["motion"]={}
        for label,vecs,steps in zip(["adapter","projector"],self.blocks,series.split([864,2],dim=1),strict=True):
            count=sum(p.numel() for p in vecs)
            value=math.sqrt(float(steps.sum())/(count*self.rate_energy))
            stats['motion'][label]=dict(rms_per_unit_rate=value,nonzero_matrix_steps=int(steps.gt(0).sum()),
                                        step_energy=float(steps.sum()),n=count)
        return stats


@torch.no_grad()
def checkpoint(opt,params):
    if opt.rule=="history":
        state=retain(opt.opts)
        assert set(state)==set(params)
        return state
    assert opt.saved['task_counter']==1 and len(opt.saved['codebooks'])==10
    stored=copy.deepcopy(opt.saved)
    for k,cb in stored['codebooks'].items():
        assert cb.c.data_ptr()!=opt.saved['codebooks'][k].c.data_ptr()
        assert torch.equal(cb.c,opt.saved['codebooks'][k].c)
    return [p.detach().to('cpu',copy=True) for p in params],stored


@torch.no_grad()
def rewind(opt,params,state):
    if opt.rule=="history":
        restore(opt.opts,state,128)
        return
    assert opt.saved['task_counter']==2 and not opt.opts
    values,opt.saved=state
    assert opt.saved['task_counter']==1
    for p,value in zip(params,values,strict=True):
        assert p.grad is None
        p.copy_(value)


def check_pair(arm1,arm2):
    assert [len(z['train']) for z in (arm1,arm2)]==[64,421]
    for j in (0,1):
        for key in ('ce','aux','norm'):
            x,y=[z['train'][j][key] for z in (arm1,arm2)]
            assert math.isclose(x,y,rel_tol=.001,abs_tol=.00001),(j,key,x,y)
    assert arm1['train'][0]['rate']==arm2['train'][0]['rate']==0.
    assert arm1['train'][1]['rate']!=arm2['train'][1]['rate']


def main():
    validate()
    aligned.check_plan()
    sample=json.loads((here/'results'/'sample.json').read_text())
    assert sample['short_is_prefix'] and sample['train_test']==0 and sample['same_evaluation_order']
    assert [v['train'] for v in sample['tasks']]==cfg['training']
    core.cfg=dict(cfg)
    assert core.teach.__globals__['cfg']['seed']==44
    i=int(os.environ['ROW'])
    rule=cfg["rules"][i]
    begin=time.monotonic()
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
                loaded_norms=norms,branches=[])
    path=here/"results"/f"partial-{i}.json"
    tests=[]
    for j,n in enumerate([8192,*cfg['branches']]):
        k=int(j>0)
        if j<2:
            batches,test=groups(core.assets,k)
            tests.append(test)
        if j==2:
            rewind(opt,params,snapshot)
            del snapshot
        if k:
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.deterministic=True
            torch.backends.cudnn.benchmark=False
        selected=batches[:math.ceil(n/cfg['batch'])]
        assert sum(len(h) for p in selected for h in p)==n
        print('branch',i,j,n,len(selected))
        arm=dict(task=k,n=n,evaluation=[],extra=[],deterministic=torch.are_deterministic_algorithms_enabled())
        result['branches'].append(arm)
        # Counterpart branches start with the same CPU and CUDA random streams.
        with torch.random.fork_rng(devices=[0],enabled=bool(k)):
            opt.start(k)
            arm['train']=core.teach(net,proc,opt,selected,params,k,begin)
            arm['memory']=opt.finish()
        print("boundary",j,arm["memory"],round(time.monotonic()-begin,1))
        core.write(result,path)
        if not k:
            snapshot=checkpoint(opt,params)
        if j==2:
            check_pair(*result['branches'][1:])
        with torch.random.fork_rng(devices=[0]):
            for field,part in (('evaluation',0),('extra',1)):
                for task,test in enumerate(tests):
                    v=core.evaluate(net,proc,test[part],k,task)
                    arm[field].append(v)
                    core.write(result,path)
                    if part:
                        hits=v['correct']+arm['evaluation'][task]['correct']
                        count=v['n']+arm['evaluation'][task]['n']
                        assert count==cfg['full'][task]
                        print('score full',j,task,hits,count,100*hits/count,round(time.monotonic()-begin,1))
    result.update(seconds=time.monotonic()-begin,peak_allocated=torch.cuda.max_memory_allocated(),
                  peak_reserved=torch.cuda.max_memory_reserved(),torch=torch.__version__)
    core.write(result,here/"results"/f"run-{i}.json")
    print("done",i,round(result["seconds"],2))


if __name__=='__main__':
    main()
