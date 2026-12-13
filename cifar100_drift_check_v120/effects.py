"""Paired decomposition at fixed, fully chosen endpoints. No model access."""
import torch
from torch.nn import functional as F


def moment_loss(old,cross,coeff,offset):
    # A common shift adds a constant to each output, without changing the fitted head.
    b=coeff[-1]+offset@coeff[:-1]
    w=torch.cat((coeff[:-1],b[None,:]))
    return float(1.+((old@w-2*cross)*w).sum()/old[-1,-1])


def score(features,w):
    return features@w[:-1]+w[-1]


def measure(z,y,k):
    assert (y<k).all() and z.shape==(len(y),k+10)
    a,i=z[:,:k].max(1)
    b=z[:,k:].amax(1)
    truth=z.gather(1,y[:,None]).squeeze(1)
    vals=[(z.square().sum(1)-2*truth+1).mean(),100.*(z.argmax(1)==y).double().mean(),
          100.*(b>a).double().mean(),100.*(i==y).double().mean(),
          (b-truth).mean(),(b-a).mean()]
    return dict(zip(("loss","accuracy","to_current","past_only","new_minus_truth","new_minus_past"),
                    torch.stack(vals).tolist()))


def split(rows):
    diff={}
    for key in rows["aa"]:
        aa,ab,ba,bb=[rows[tag][key] for tag in ("aa","ab","ba","bb")]
        z=.5*((ba-aa)+(bb-ab))
        w=.5*((ab-aa)+(bb-ba))
        assert abs(bb-aa-z-w)<1.e-10
        diff[key]=dict(total=bb-aa,feature=z,head=w,interaction=bb-ab-ba+aa)
    return diff


@torch.no_grad()
def inspect(old,cross,entry,y,a,b):
    # All matrices are in a common task-entry coordinate system.
    k=a["w"].shape[-1]-10
    parts={"a":a,"b":b}
    assert a["x"].shape==b["x"].shape==entry.shape
    cells={i+j:measure(score(p["x"],q["w"]),y,k) for i,p in parts.items() for j,q in parts.items()}
    change=split(cells)
    for key,p in parts.items():
        delta=p["shift"]
        w=p["w"]
        cells["entry_"+key]=measure(score(entry,w),y,k)
        cells["moved_"+key]=measure(score(entry+delta,w),y,k)
        cells["stored_"+key]=dict(loss=moment_loss(old,cross,w,torch.zeros_like(delta)))
        cells["shift_"+key]=dict(loss=moment_loss(old,cross,w,delta))
    dx=b["x"]-a["x"]
    m=dx.mean(0)
    d=b["shift"]-a["shift"]
    cells["predicted"]=measure(score(a["x"]+d,b["w"]),y,k)
    cells["without_mean"]=measure(score(b["x"]-m,b["w"]),y,k)
    cells["without_estimate"]=measure(score(b["x"]-d,b["w"]),y,k)
    v=b["w"][:-1]
    drift_mm=m@v
    drift_dd=d@v
    info=dict(shift=m.norm().item(),estimate=d.norm().item(),
              cosine=float(F.cosine_similarity(m,d,dim=0)),
              actual_energy=float(drift_mm.square().sum()),
              difference_energy=float((drift_mm-drift_dd).square().sum()),
              all_energy=float((dx@v).square().sum(1).mean()))
    return dict(cells=cells,difference=change,motion=info)
