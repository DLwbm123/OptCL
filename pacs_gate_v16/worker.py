import ast
import csv
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path.cwd()
REF = ROOT / 'reference'
sys.path.insert(0, str(REF))
from models import get_resnet18_PACS
from fogo_config import get_fogo_config
from interventions.fogo import get_fogo_optimizer
from interventions.muon import SingleDeviceMuonWithAuxAdam
from interventions.cl_methods import EWC, DERPlusPlus
from memory import FunctionalMemory

# Use the upstream optimizer factory verbatim without its unrelated CLI/wandb imports.
factory = next(f for f in ast.parse((REF/'train.py').read_text()).body
               if isinstance(f,ast.FunctionDef) and f.name=='get_optimizer')
exec(compile(ast.Module(body=[factory],type_ignores=[]),str(REF/'train.py'),'exec'))

def save(path,data):
    path=Path(path)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False)+'\n')
    tmp.replace(path)

def timepoint():
    torch.cuda.synchronize()
    return time.monotonic()

def peers():
    command=['nvidia-smi','-i',os.environ['RUN_DEVICE'],'--query-compute-apps=pid','--format=csv,noheader,nounits']
    result=subprocess.run(command,capture_output=True,text=True,timeout=10,check=True)
    return sum(v.strip().isdigit() and int(v.strip())!=os.getpid() for v in result.stdout.splitlines())

def numeric_bytes(obj,model):
    # Count unique CPU/GPU numerical storage owned by the optimizer, excluding shared model tensors.
    excluded={p.untyped_storage().data_ptr() for p in model.parameters()}
    seen=set()
    storage=set()
    def visit(v):
        if id(v) in seen: return 0
        seen.add(id(v))
        if isinstance(v,torch.Tensor):
            s=v.untyped_storage(); key=(str(v.device),s.data_ptr())
            if s.data_ptr() in excluded or key in storage: return 0
            storage.add(key)
            return s.nbytes()
        if isinstance(v,dict): return sum(visit(x) for x in v.values())
        if isinstance(v,(list,tuple)): return sum(visit(x) for x in v)
        if isinstance(v,(torch.optim.Optimizer,)) or type(v).__module__.startswith('interventions'):
            return visit(vars(v))
        return 0
    return visit(obj)

class Images:
    def __init__(self):
        with open('results/split.csv') as f:
            self.rows=list(csv.DictReader(f))
        self.pixels=np.load('cache/pixels.npy',mmap_mode='r')
        self.mean=torch.tensor([.485,.456,.406],device='cuda').view(1,3,1,1)
        self.std=torch.tensor([.229,.224,.225],device='cuda').view(1,3,1,1)

    def load(self,domain,part):
        ids=[int(r['row_id']) for r in self.rows if r['domain']==domain and r['partition'] in part]
        labels=[int(self.rows[i]['label']) for i in ids]
        return torch.from_numpy(self.pixels[ids]).to('cuda'),torch.tensor(labels,device='cuda')

    def batches(self,pair,seed=None):
        x,y=pair
        if seed is None:
            order=torch.arange(len(y),device='cuda')
        else:
            gen=torch.Generator(device='cuda').manual_seed(seed)
            order=torch.randperm(len(y),generator=gen,device='cuda')
        for idx in order.split(32):
            b=x[idx].permute(0,3,1,2)
            if seed is not None:
                flip=torch.rand(len(idx),generator=gen,device='cuda')<.5
                b=torch.where(flip[:,None,None,None],b.flip((3,)),b)
            yield (b.float()/255-self.mean)/self.std,y[idx]

@torch.no_grad()
def acc(model,data,pair):
    model.eval()
    correct=torch.zeros((),device='cuda')
    for x,y in data.batches(pair):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            correct+=(model(x).argmax(1)==y).sum()
    return 100*correct.item()/len(pair[1])

def trajectory(cfg):
    seed,domains,arm,cl=cfg['seed'],cfg['order'],cfg['arm'],cfg['cl']
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    torch.hub.set_dir(str(ROOT/'cache/hub'))
    data=Images()
    model=get_resnet18_PACS(pretrained=True).to('cuda')
    # Upstream's shape probe trains BN on zeros before the real run. Restore ImageNet BN buffers.
    pretrained=torch.load('cache/hub/checkpoints/resnet18-f37072fd.pth',map_location='cpu',weights_only=True)
    for name,b in model.backbone.named_buffers():
        if name in pretrained: b.copy_(pretrained[name])
    del pretrained
    start=timepoint()
    mem=FunctionalMemory(model) if arm=='optcl' else None
    ewc=EWC(model,lambda_ewc=5000.,mode='online') if cl=='ewc' else None
    der=DERPlusPlus(buffer_size=100,replay_batch_size=32,alpha=.1,beta=.5) if cl=='derpp' else None
    books=None; curve=[]; elapsed=0.; state_max=0; cl_max=0; peak=0
    counts=[peers()]
    test=[]
    settings=SimpleNamespace(model='RESNET18_PACS',optimizer=arm,lr=cfg['mult']*5e-5,
                             fogo=get_fogo_config(domains,has_reg=bool(ewc),has_replay=bool(der)))
    stage=cfg['stage']
    for j,domain in enumerate(domains):
        train=data.load(domain,('train','decision','cal') if stage=='table' else ('train',))
        split={'table':'test','confirm':'decision','timing':'decision','cal':'cal','smoke':'cal'}[stage]
        test.append(data.load(domain,(split,)))
        torch.cuda.reset_peak_memory_stats()
        t=timepoint()
        opt=get_optimizer(model,settings,saved_codebooks=books,task_id=j)
        if arm=='fogo':
            opt.set_task(j); opt.begin_task_snapshot()
        books=None
        elapsed+=timepoint()-t
        for epoch in range(1 if stage=='smoke' else 15):
            t=timepoint()
            model.train()
            for layer in model.modules():
                if isinstance(layer,nn.modules.batchnorm._BatchNorm): layer.eval()
            for n,(x,y) in enumerate(data.batches(train,seed*10000+j*100+epoch)):
                opt.zero_grad()
                if mem: mem.begin()
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    logits=model(x)
                    if mem: mem.end_forward()
                    loss=F.cross_entropy(logits,y)
                    if der and j: loss=loss+der.replay_loss(model,torch.device('cuda'))
                if ewc and j: loss=loss+ewc.penalty()
                if der: der.observe(x,y,logits.detach().float())
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                if mem: mem.project()
                if stage=='smoke' and n==39: break
            elapsed+=timepoint()-t
            peak=max(peak,torch.cuda.max_memory_allocated())
            extra=[v for bank in mem.banks for v in bank.tensors()] if mem else []
            state_max=max(state_max,numeric_bytes([opt,extra],model))
            cl_max=max(cl_max,numeric_bytes([der,ewc],model))
            if mem:
                # Upper-bound transient observations between epoch samples for the 1.10x decision.
                observed_upper=8*sum(b.weight.shape[0]*4 for b in mem.banks)+sum(b.weight.shape[1]*4 for b in mem.banks)
                state_max=max(state_max,numeric_bytes([opt,extra],model)+observed_upper)
            row=[acc(model,data,pair) for pair in test]
            curve.append(dict(domain=j,epoch=epoch+1,acc=row))
            counts.append(peers())
            save('progress.'+os.environ['RUN_DEVICE']+'.json',{'id':cfg['id'],'domain':j,'epoch':epoch+1,'train_s':elapsed})
        t=timepoint()
        if arm=='fogo':
            opt.freeze_current_codebooks(); books=opt.codebook_state_dict()
        if ewc and j+1<len(domains):
            ewc.update(data.batches(train,seed*10000+j*100+88),torch.device('cuda'),n_samples=1024)
        elapsed+=timepoint()-t
        state_max=max(state_max,numeric_bytes([opt,books,extra],model))
        cl_max=max(cl_max,numeric_bytes([der,ewc],model))
        del opt, train
    if mem and stage=='smoke':
        assert sum(b.admitted for b in mem.banks)>0,'target memory never wrote in smoke'
    final=curve[-1]['acc']
    drops=[max(r['acc'][j] for r in curve if len(r['acc'])>j)-a for j,a in enumerate(final[:-1])]
    return dict(**cfg,ap=float(np.mean(final)),af=float(np.mean(drops)),old=next(r['acc'][0] for r in reversed(curve) if r['domain']==0),
                new=final[-1],auc=float(np.mean([r['acc'][-1] for r in curve if r['domain']==len(domains)-1])),
                train_s=elapsed,wall_s=timepoint()-start,state_bytes=state_max,peak_bytes=peak,cl_bytes=cl_max,
                concurrent_samples=sum(p>0 for p in counts),timing_samples=len(counts),curve=curve,
                slots=[b.admitted for b in mem.banks] if mem else [])

if __name__=='__main__':
    cfg=json.loads(Path(os.environ['RUN_CONFIG']).read_text())
    save(Path('results')/(cfg['id']+'.json'),trajectory(cfg))
