"""Paired error counts for two observation times, no model or learning dependencies."""
import torch


def class_mean(values,y,n):
    # Equal-sized, potentially unsorted label blocks. Do not use CUDA reductions with atomic writes.
    assert values.ndim==2 and y.ndim==1 and len(values)==len(y)
    order=y.argsort(stable=True)
    sorted_labels=y[order].reshape(n,-1)
    assert torch.all(sorted_labels==torch.arange(n,device=y.device)[:,None])
    return values[order].reshape(n,-1,values.shape[1]).mean(1)[y]


def reflect(u,v,labels,k):
    # A simultaneous orthogonal transformation of rows that fixes each class indicator.
    x=torch.cat((u,v),1)
    z=2*class_mean(x,labels,k)-x
    def gram(t):
        a=torch.cat((t,torch.ones_like(t[:,:1])),1)
        a=a[labels.argsort(stable=True)].reshape(k,-1,a.shape[1])
        return a.transpose(1,2)@a
    left,right=gram(x),gram(z)
    residual=float(((left-right).abs().amax((1,2))/left.abs().amax((1,2)).clamp_min(1)).max())
    return z[:,:u.shape[1]],z[:,u.shape[1]:],residual


def stats(u,v,y,actual):
    def err(z):
        return float((z.square().sum(1)-2*z.gather(1,y[:,None]).flatten()+1.).mean())
    hits=[(z.argmax(1)==y).to(torch.int64) for z in (u,v)]
    change=hits[1]-hits[0]
    return dict(initial=int(hits[0].sum()),terminal=int(hits[1].sum()),
                won=int((change>0).sum()),lost=int((change<0).sum()),
                common_win=int(((change>0)&(actual>0)).sum()),
                common_loss=int(((change<0)&(actual<0)).sum()),
                reversed=int(((change*actual)<0).sum()),
                a_loss=err(u),b_loss=err(v))


@torch.no_grad()
def compare(entry,y,a,b):
    k=a["w"].shape[1]-10
    def score(x,c):
        return x@c["w"][:-1]+c["w"][-1]
    u,v=score(a["x"],a),score(b["x"],b)
    assert u.shape==v.shape==(len(y),k+10)
    actual=(v.argmax(1)==y).long()-(u.argmax(1)==y).long()
    shift=b["shift"]-a["shift"]
    dx=b["x"]-a["x"]
    pairs={
        "actual":(u,v),
        "entry":(score(entry,a),score(entry,b)),
        "shifted":(score(entry+a["shift"],a),score(entry+b["shift"],b)),
        "fixed_A":(u,score(a["x"],b)),
        "from_A":(u,score(a["x"]+shift,b)),
        "true_average":(u,score(a["x"]+dx.mean(0),b)),
        "true_by_class":(u,score(a["x"]+class_mean(dx,y,k),b)),
    }
    reports={}
    for name in ("actual","shifted"):
        x,z,residual=reflect(*pairs[name],y,k)
        pairs[name+"_reflection"]=(x,z)
        reports[name]=residual
    rows={name:stats(*points,y,actual) for name,points in pairs.items()}
    return dict(count=len(y),moments=reports,rows=rows)
