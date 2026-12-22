"""A paired run on the first two CL4VQA tasks. This program never writes examples."""
import json, math, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
cfg=json.loads((root/"plan.json").read_text())
assets=Path(os.environ.get("ASSETS",root/"assets")).resolve()
clip=Path(os.environ["CLIP_DIR"]).resolve()
sys.path.insert(0,str(assets))
from inputs import Processor
from stream import build
from model import VisualQA
from optim import Optimizers

def move(pack):
    return tuple(x.cuda(non_blocking=True) for x in pack)

def prepared(proc,batches,train):
    with ThreadPoolExecutor(1) as pool:
        future=None
        for batch in batches:
            nxt=pool.submit(proc.prepare,batch,train)
            if future is not None:yield future.result()
            future=nxt
        if future is not None:yield future.result()

@torch.inference_mode()
def evaluate(net,proc,items,stage,k):
    net.eval()
    tok=proc.tokenizer
    batch=cfg["eval_micro"]
    hits=[]
    lengths=[]
    start=time.monotonic()
    batches=[items[j:j+batch] for j in range(0,len(items),batch)]
    for i,(rows,cpu) in enumerate(zip(batches,prepared(proc,batches,False))):
        data=move(cpu)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            emb=net.embeddings(data)
            out=net.lm.generate(inputs_embeds=emb,attention_mask=data[1],
                    do_sample=False,num_beams=1,use_cache=True,max_new_tokens=1024,
                    eos_token_id=tok.eos_token_id,pad_token_id=tok.pad_token_id)
        answers=tok.batch_decode(out.cpu(),skip_special_tokens=True)
        for text,item in zip(answers,rows):
            pred=text.strip().removesuffix("</s>").strip()
            hits.append(int(pred.upper()==item["answer"].upper()))
        lengths.extend(out.ne(tok.pad_token_id).sum(1).tolist())
        if i==0 or (i+1)%8==0:
            print("eval",stage,k,len(hits),sum(hits),max(lengths),round(time.monotonic()-start,2))
    assert len(hits)==len(items)
    return dict(stage=stage,task=k,n=len(hits),correct=sum(hits),
                accuracy=100*sum(hits)/len(hits),max_tokens=max(lengths),
                mean_tokens=sum(lengths)/len(lengths),at_limit=lengths.count(1024),
                seconds=time.monotonic()-start,bits="".join(map(str,hits)))

def teach(net,proc,opt,batches,params,k,t0):
    net.train()
    net.vision.eval()
    rows=[]
    halves=[h for pair in batches for h in pair]
    it=prepared(proc,halves,True)
    for j in range(len(batches)):
        start=time.monotonic()
        net.zero_grad(set_to_none=True)
        record=[]
        for r in range(2):
            ids,mask,labels,index,pixels=next(it)
            nvalid=labels[:,1:].ne(-100).sum().item()
            assert nvalid>0
            # Match each rank's token-mean CE even when a smaller physical microbatch is needed.
            for a in range(0,len(ids),cfg['micro']):
                b=min(len(ids),a+cfg['micro'])
                count=labels[a:b,1:].ne(-100).sum().item()
                assert count>0
                pack=move(tuple(x[a:b] for x in (ids,mask,labels,index,pixels)))
                torch.cuda.manual_seed(cfg["seed"]+k*1_000_000+j*100+r*32+a)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    ce,aux=net(pack)
                    loss=ce*(count/nvalid)+cfg["aux"]*aux*((b-a)/len(ids))
                (loss*.5).backward()
                net.clear_aux()
                record.append(torch.stack([ce.detach()*(count/nvalid),aux.detach()*((b-a)/len(ids))]))
        norm=torch.nn.utils.clip_grad_norm_(params,cfg["grad_clip"],error_if_nonfinite=True)
        if j==0:assert all(p.grad is not None for p in params)
        ratio=opt.step(j,len(batches))
        torch.cuda.synchronize()
        ce,aux=(torch.stack(record).sum(0)*.5).tolist()
        assert math.isfinite(ce+aux)
        info=dict(step=j+1,ce=ce,aux=aux,norm=float(norm),rate=ratio,
                  seconds=time.monotonic()-start)
        rows.append(info)
        if j<3 or (j+1)%4==0 or j+1==len(batches):
            print("train",k,j+1,round(ce,5),round(aux,4),round(float(norm),5),
                round(ratio,5),round(info["seconds"],2),round(time.monotonic()-t0,1),
                round(torch.cuda.max_memory_reserved()/2**30,2))
    net.zero_grad(set_to_none=True)
    return rows

def write(data,path):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,allow_nan=False,indent=1)+"\n")
    tmp.replace(path)

def main():
    i=int(os.environ["ROW"])
    t0=time.monotonic()
    rule=cfg["rules"][i]
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
    proc=Processor(assets,clip,cfg)
    print("loading",i)
    net=VisualQA(assets,clip,cfg).cuda()
    params=[p for p in net.parameters() if p.requires_grad]
    trainable=sum(p.numel() for p in params)
    total=sum(p.numel() for p in net.parameters())
    print("weights",i,trainable,total,round(time.monotonic()-t0,1))
    opt=Optimizers(net,cfg,rule)
    result=dict(job=cfg['jobs'][i],rule=rule,trainable=trainable,total=total,
                tasks=[],evaluation=[],seed=cfg['seed'])
    evalsets=[]
    for k in range(len(cfg["tasks"])):
        batches,ev=build(cfg,assets,k)
        evalsets.append(ev)
        opt.start(k)
        steps=teach(net,proc,opt,batches,params,k,t0)
        info=opt.finish()
        print('boundary',k,info,round(time.monotonic()-t0,1))
        result['tasks'].append(dict(task=k,train=steps,memory=info))
        del batches
        write(result,Path(f"results/partial-{i}.json"))
        for task,test in enumerate(evalsets):
            ev=evaluate(net,proc,test,k,task)
            result['evaluation'].append(ev)
            print('score',k,task,ev['correct'],ev['n'],ev['accuracy'],round(time.monotonic()-t0,1))
            write(result,Path(f"results/partial-{i}.json"))
    result.update(seconds=time.monotonic()-t0,peak_allocated=torch.cuda.max_memory_allocated(),
                  peak_reserved=torch.cuda.max_memory_reserved(),torch=torch.__version__)
    write(result,Path(f"results/run-{i}.json"))
    print("done",i,round(result['seconds'],2))
if __name__=='__main__':main()
