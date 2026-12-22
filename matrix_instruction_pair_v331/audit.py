"""Read-only supervision and reference routing audits. No retained text or images."""
from pathlib import Path
import json, os, sys
import math, collections, torch, contextlib, io
from stream import build
from inputs import encode,Processor
def audit_inputs(cfg,base,clip):
    proc=Processor(base,clip,cfg)
    tok=proc.tokenizer
    out=[]
    for k,task in enumerate(cfg['tasks']):
        batches,tests=build(cfg,base,k)
        train=[row for pair in batches for half in pair for row in half]
        c=collections.Counter()
        c['dialogs_all']=len(json.loads((base/'qa'/f'train_q_{task}.json').read_text()))
        c['dialogs_sample']=len(train)
        c['train_steps']=len(batches)
        c['train_batches_full']=math.ceil(c['dialogs_all']/cfg['batch'])
        for row in train:
            ids,labels,z=encode(tok,row,True,cfg['length'])
            c['truncated_or_at_limit']+=int(len(ids)==cfg['length'])
            assert all(v==-100 for v in labels[z:z+576])
            c['dialogs_ignored']+=int(all(v==-100 for v in labels))
            expected=[a['value'].strip() for a in row['conversations'][1::2]]
            c['turns']+=len(expected)
            outputs=[]
            buf=[]
            for v in labels:
                if v==-100: continue
                c['supervised_tokens']+=1
                if v==tok.eos_token_id:
                    outputs.append(tok.decode(buf,skip_special_tokens=True).strip())
                    buf=[]
                else:buf.append(v)
            c['eos_count']+=len(outputs)
            c['turn_count_mismatch']+=int(len(outputs)!=len(expected))
            c['mismatched_answers']+=sum(a!=b for a,b in zip(outputs,expected))
            c['missing_eos']+=int(bool(buf))
        c['test']=len(tests)
        c['unique_qid']=len({row['question_id'] for row in tests})
        for row in tests:
            ids,labels,z=encode(tok,row,False,cfg['length'])
            assert all(v==-100 for v in labels)
            c['bad_suffix']+=int(not tok.decode(ids[z+576:]).endswith(' ASSISTANT:'))
            c['blank_answer']+=int(not row['answer'].strip())
            c['answer_whitespace']+=int(row['answer'].strip()!=row['answer'])
        out.append(dict(task=task,**dict(c)))
    return out


def audit_optimizer(cfg,base):
    import sys
    from types import SimpleNamespace
    from torch import nn
    from model import Experts
    from optim import Optimizers
    torch.manual_seed(cfg['seed'])
    sys.path.insert(0,str(base))
    net=nn.Module()
    net.lm=nn.Module()
    net.lm.model=nn.Module()
    net.lm.model.layers=nn.ModuleList()
    for i in range(32):
        layer=nn.Module()
        layer.mlp=nn.Module()
        for name,m,n in [('gate_proj',4096,11008),('up_proj',4096,11008),('down_proj',11008,4096)]:
            setattr(layer.mlp,name,Experts(SimpleNamespace(in_features=m,out_features=n),cfg))
        net.lm.model.layers.append(layer)
    net.mm_projector=nn.Sequential(nn.Linear(1024,4096),nn.GELU(),nn.Linear(4096,4096))
    opt=Optimizers(net,cfg,'reference')
    with contextlib.redirect_stdout(io.StringIO()):
        opt.start(0)
        f=opt.opts[0]
        buckets=collections.Counter(f._stage_of(p) for p in net.parameters())
        groups=[]
        for g in f.param_groups:
            count=sum(f._use_fogo(p,g) for p in g['params'])
            groups.append(dict(n=len(g['params']),matrix=count,other=len(g['params'])-count,
                               lr=g['lr'],sigma=g['sigma'],min_side=g['min_fogo_dim']))
        old=[]
        for p in net.parameters():
            old.append(p.detach().clone())
            p.grad=torch.randn_like(p)
        nn.utils.clip_grad_norm_(net.parameters(),cfg['grad_clip'])
        ratio=opt.step(2,64)
        assert ratio==1
        steps={'adapter':[],'projector':[],'bias':[]}
        for (name,p),w in zip(net.named_parameters(),old):
            key='bias' if p.ndim==1 else ('projector' if name.startswith('mm_projector.') else 'adapter')
            steps[key].append(float((p.detach()-w).norm()/math.sqrt(w.numel())))
        signed={k:dict(n=len(a),minimum=min(a),maximum=max(a),mean=sum(a)/len(a)) for k,a in steps.items()}
        return dict(synthetic=True,stages=dict(buckets),groups=groups,
                    n_codebooks=len(f._codebooks),actual_first_full_rate_rms=signed)


if __name__=="__main__":
    root=Path(__file__).resolve().parent
    base=Path(os.environ.get('ASSETS',root/'assets')).resolve()
    cfg=json.loads((root/'plan.json').read_text())
    sys.path.insert(0,str(root.parent))
    print(json.dumps(dict(supervision=audit_inputs(cfg,base,Path(os.environ['CLIP_DIR'])),
                          routing=audit_optimizer(cfg,base)),indent=2))
