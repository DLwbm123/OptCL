"""Use frozen endpoints to distinguish replay fit, batch statistics and old transfer."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def cosine(u,v):
    return float(F.cosine_similarity(u.flatten(),v.flatten(),dim=0,eps=1.e-15))


def probe(scores,features,y,group,stored):
    logits=scores.double()
    active=group[y]
    ce=logits.softmax(1)-F.one_hot(y,num_classes=logits.size(1))
    hard=logits.argmax(1)
    hi=logits[:,group].amax(1)
    others=logits[:,~group].amax(1)
    gap=hi-others
    curves=[]
    parts={}
    for name,index in (("old",~active),("new",active)):
        g=ce[index]
        h=features[index].double()
        assert h.size(0)>0
        avg=lambda term:float(term[index].double().mean())
        curves.append(dict(split=name,n=int(index.sum()),acc=avg(hard==y),
                       predicted_new=avg(group[hard]),new_margin=avg(gap),
                       confidence=avg(logits.softmax(1).amax(1)),ce=avg(F.cross_entropy(logits,y,reduction="none"))))
        if name=="old":
            def add(key,d):
                parts[key]=(d.T@h)/h.size(0)
                parts[key+"_mean"]=d.mean(0)[:,None]*h.mean(0)[None,:]
                parts[key+"_center"]=parts[key]-parts[key+"_mean"]
            add("hard",g)
            if stored is not None:
                derivative=.5*g+(.2/logits.size(1))*(logits[index]-.5*stored[index].double())
                add("replay",derivative)
    return curves,parts


@torch.no_grad()
def evaluate(model,task,replay,stage,classes,seed):
    device=next(model.parameters()).device
    assert replay.alpha==.1 and replay.beta==.5 and replay.temperature==2.
    reservoir=replay.buffer._data
    assert len(reservoir)==500
    bx,by,bs=[torch.stack(v) for v in zip(*reservoir,strict=True)]
    assert bs.shape==(500,100)
    oldnew=[z for v in task._task_test_datasets[:stage] for z in v]
    hx=torch.stack([z[0] for z in oldnew])
    hy=torch.tensor([int(z[1]) for z in oldnew],dtype=torch.long)
    assert len(hy)==500*stage
    group=torch.zeros(100,dtype=torch.bool)
    group[classes]=True
    assert int(group[hy].sum())==500
    original=[(m,m.training) for m in model.modules()]
    head=[m for m in model.modules() if isinstance(m,nn.Linear)][-1]
    states=dict(model.named_buffers())
    modes,align=[],[]
    try:
        model.eval()
        for replace in (False,True):
            if replace:
                for m in model.modules():
                    if isinstance(m,nn.modules.batchnorm._BatchNorm):
                        m.train()
            stats={k:v.clone() for k,v in states.items()}
            views={}
            for title,x,y,target in [("buffer",bx,by,bs),("heldout",hx,hy,None)]:
                idx=torch.randperm(len(y),generator=torch.Generator().manual_seed(seed+stage*101))
                outputs,inputs=[],[]
                def collect(module,args,output):
                    inputs.append(args[0].detach().cpu())
                hook=head.register_forward_hook(collect)
                try:
                    chunks=idx.split(32 if replace else 256)
                    for ids in chunks:
                        outputs.append(torch.func.functional_call(model,stats,(x[ids].to(device),)).cpu())
                finally:
                    hook.remove()
                order=idx.argsort()
                z,h=torch.cat(outputs)[order],torch.cat(inputs)[order]
                check=F.linear(h[:8],head.weight.cpu(),None if head.bias is None else head.bias.cpu())
                assert z.shape==(len(y),100) and torch.allclose(z[:8],check,atol=1.e-4,rtol=1.e-4)
                rows,points=probe(z,h,y,group,target)
                views[title]=points
                modes.extend(dict(source=title,batch=replace,**line) for line in rows)
            a,b=views["buffer"],views["heldout"]
            for name in ["hard","replay"]:
                for kind in ["","_mean","_center"]:
                    u,v=a[name+kind],b["hard"+kind]
                    align.append(dict(batch=replace,source=name,component=kind[1:] or "full",
                                  cosine=cosine(u,v),draw_norm=float(u.norm()),held_norm=float(v.norm())))
    finally:
        for m,flag in original:
            m.training=flag
    return dict(scores=modes,alignment=align)
