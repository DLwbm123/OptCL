"""Replay the unmodified endpoint for the two streams with differing A counts."""
from pathlib import Path
import json
import os
import torch
from torch.nn import functional as F
from train import prior

source=prior["source"]
measuring=prior["measuring"]


def run(i,cfg):
    recorded=json.loads(Path(f"results/pair-{i:02d}.json").read_text())
    t=source["Task"](i,cfg)
    assert t.text and t.kind==recorded["kind"] and t.seed==recorded["seed"]
    old=prior["oldrun"]["columns"](t)
    new=t.task.by_order[15:30].sort().values
    del t.task.panel_ids
    mem=prior["prior"]["collect"](t,old)
    mem.full_static=None
    t.start()
    for j,(x,y) in t.batches():
        t.advance(j,x,y)
    assert j==t.steps
    del mem,t.opt
    a,b=t.check[:len(t.check)//2],t.check[len(t.check)//2:]
    left,right=prior["halves"](a,len(new))
    valid=t.task.valid[1]
    def read(groups,grad,full_width=False):
        data={}
        with torch.set_grad_enabled(grad),measuring(t):
            for ids in groups:
                if full_width:
                    fn=t.task.scores.__func__.__globals__["last_scores"]
                    idx=torch.as_tensor(ids,device=t.task.device)
                    z=fn(t.task.model,t.task.tokens[idx,:int(t.task.lens[a].max())],t.task.lengths[idx])
                    y=t.task.targets[idx]
                else:
                    z,y=t.task.scores(ids)
                z=z.detach().float()
                main=z.gather(1,y[:,None]).flatten()
                out,c=z.index_fill(1,new,-torch.inf).max(1)
                miss=(main<out)|((main==out)&(y>c))
                ce=F.cross_entropy(z,y,reduction="none")
                for k,flag,d,loss in zip(ids.tolist(),miss.tolist(),(main-out).tolist(),ce.tolist()):
                    data[k]=(flag,d,loss)
        return data
    def chunks(ids,n):
        return [ids[j:j+n] for j in range(0,len(ids),n)]
    def compare(pair,alt):
        assert set(pair)==set(alt)
        flips=[k for k in pair if pair[k][0]!=alt[k][0]]
        return dict(misses=sum(v[0] for v in alt.values()),flips=len(flips),
                    tied_flips=sum(pair[k][1]==0 or alt[k][1]==0 for k in flips),
                    max_margin_change=max(abs(pair[k][1]-alt[k][1]) for k in pair),
                    max_abs_margin_at_flip=max([abs(x[k][1]) for x in (pair,alt) for k in flips] or [0.]))
    result=dict(i=i,dtype=str(next(t.model.parameters()).dtype))
    for name,ids,n in (("risk",a,60),("check",b,60),("new",valid,64)):
        base=read(chunks(ids,n),False)
        same=read(chunks(ids,n),True)
        ref=recorded["arms"]["base"][name]
        ce=sum(v[2] for v in base.values())/len(base)
        item=dict(misses=sum(v[0] for v in base.values()),ce_error=abs(ref["ce"]-ce),
                  same_groups=compare(base,same))
        assert ref["n"]-ref["cross"]==item["misses"] and item["ce_error"]<1.e-6
        if name=="risk":
            item["halves"]=compare(base,read([left,right],True))
            item["both_full_width"]=compare(read(chunks(a,60),True,True),read([left,right],True,True))
            item["half_widths"]=[int(t.task.lens[v].max()) for v in (left,right)]
            item["base_widths"]=[int(t.task.lens[v].max()) for v in chunks(a,60)]
            assert item["halves"]["misses"]==sum(recorded["plan"]["missed"].values())
        if name=="check":
            item["groups64"]=compare(base,read(chunks(ids,64),True))
        result[name]=item
    return result


if __name__=="__main__":
    source["setup"]()
    index=(15,18)[int(os.environ["LANE"])]
    stats=run(index,json.loads(Path("lock.json").read_text()))
    with Path(f"results/audit-{index}.json").open("x") as f:
        json.dump(stats,f,indent=2)
    print("verified",index,flush=True)
