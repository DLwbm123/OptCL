"""Local linear objective on the exact discrete action set around an accepted writeback."""
import numpy as np
import torch
from allocation import allocate,values
from integer import refine


def metric(cost,w,parent):
    axis=cost.axes
    def sq(d):
        return torch.cat([v.double().square().sum((1,2)) for v in axis.pairs(d)])
    writes=(w,w+axis.change(cost.cap).float(),w+axis.change(-cost.cap).float())
    energy=torch.stack([sq(v-w) for v in writes],1).cpu().numpy()
    distance=torch.stack([sq(v-parent) for v in writes],1).cpu().numpy()
    return energy,distance


def limits(unit,denom,ref,inc,radius):
    a,b=values(unit,ref),values(unit,inc)
    # Old teacher, current full CE, memory, within, consensus, recovery, displacement.
    return {0:-2.,1:-2.,5:a[0],6:min(a[1],b[1]),7:min(0.,a[2],b[2]),
            8:min(0.,a[3],b[3]),9:min(0.,a[4],b[4]),10:a[7],11:-(radius**2)*denom}


def score_arrays(unit,signal,allow,distance,energy,inc):
    n=len(inc)
    denom=float(energy[np.arange(n),inc].sum())
    t=float(distance.max(1).sum())
    scale=float(np.where(allow,np.abs(signal),0.).max(1).sum())
    benefit=signal/(scale or 1.)
    z=np.zeros_like(benefit)
    rows=np.stack([benefit,benefit,z,z,z,*unit[:5],unit[7],-distance/(t or 1.)])
    return rows,denom/(t or 1.),scale


def search(unit,signal,cost,reference,parent,radius,cfg):
    allow,energy,distance=cost
    g,denom,scale=score_arrays(unit,signal,allow,distance,energy,parent)
    if scale==0. or denom==0.:
        return parent,dict(scale=scale,lower=0.,upper=0.,partial=0,source="flat",overflow=False,
                             attempts=[],predicted=0.)
    floor=limits(unit,denom,reference,parent,radius)
    ix,info=allocate(g,allow,parent,floor,cfg,refine=refine)
    preds=values(g,ix)[0]-values(g,parent)[0]
    assert preds>=-1.e-9
    info.update(scale=scale,predicted=float(preds*scale))
    return ix,info
