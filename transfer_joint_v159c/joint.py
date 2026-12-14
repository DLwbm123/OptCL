"""Finite, two-margin risk on an empirical set of perturbations, with paired teacher descent."""
import numpy as np
import torch
from direction import limits,score_arrays
from allocation import allocate,values
from integer import refine
from signed import net_losses


def teacher_score(target,z,index):
    # The same number as v159b, now differentiated at H.
    old,q=target
    log_p=z.float().log_softmax(1).index_select(1,old)
    return -(q[index:index+len(z)]*log_p).sum(1).double()


def probabilities(m,won,donors,exclude=None):
    """Integrate the interval of winning amplitudes for each pair of rows."""
    assert m.ndim==donors.ndim==2 and m.shape[1]==donors.shape[1]==2 and len(donors)>1
    d=donors[None,:,:]
    threshold=(-m[:,None,:]/torch.where(d!=0,d,torch.ones_like(d))).clamp(-1.,1.)
    lo=torch.where(d>0,threshold,-torch.ones_like(threshold))
    hi=torch.where(d<0,threshold,torch.ones_like(threshold))
    valid=((d!=0)|won[:,None,:]).all(-1)
    shared=(hi.amin(-1)-lo.amax(-1)).relu()*.5
    product=(.5*(hi-lo)).prod(-1)
    if exclude is not None:
        assert 0<=exclude<=len(donors)-len(m)
        rows=torch.arange(len(m),device=m.device)
        valid[rows,rows+exclude]=False
    n=len(donors)-int(exclude is not None)
    def error(win):
        return 1.-(win*valid).sum(1)/n
    return error(shared),error(product)


class Panel:
    def fit(self,before,h):
        self.donors=(h[0]-before[0]).detach()
        self.set_reference(h,True)
        inside,outside=self.donors.T
        return dict(n=len(inside),ms_within=float(inside.square().mean()),
                    ms_cross=float(outside.square().mean()),mean_product=float((inside*outside).mean()))

    def set_reference(self,h,decision=False):
        self.correct=h[1].all(1)
        self.decision=decision

    def __call__(self,current,index,metrics):
        m,won,_=current
        coupled,independent=probabilities(m,won,self.donors,index if self.decision else None)
        right=won.all(1)
        h=self.correct[index:index+len(m)]
        return dict(coupled=coupled,independent=independent,joint=coupled,
                    joint_independent=independent,joint_net=metrics["net"],joint_ce=metrics["cross_entropy"],
                    h_lost=(h&~right).double(),h_won=(~h&right).double(),
                    active_misses=((~right)&(coupled>0)&(coupled<1)).double())


def centered(g,allowed,origin):
    difference=g-g[np.arange(len(origin)),origin][:,None]
    scale=float(np.where(allowed,abs(difference),0.).max(1).sum())
    return difference/(scale or 1.),scale


def common_search(unit,new,teacher,cost,reference,parent,radius,cfg):
    """Optimize the common improvement, using H as a feasible zero for both objectives."""
    allow,energy,distance=cost
    scores,denom,_=score_arrays(unit,new,allow,distance,energy,parent)
    scores[0],sn=centered(new,allow,parent)
    scores[1],st=centered(teacher,allow,parent)
    if min(sn,st,denom)==0.:
        return parent,dict(lower=0.,upper=0.,partial=0,source="flat",overflow=False,
            attempts=[],predicted=0.,predicted_new=0.,predicted_teacher=0.,scale_new=sn,scale_teacher=st)
    floor=limits(unit,denom,reference,parent,radius)
    action,proof=allocate(scores,allow,parent,floor,cfg,refine=refine)
    improve=values(scores,action)[:2]
    value=float(improve.min())
    assert value>=-1.e-10 and abs(value-proof["lower"])<1.e-9
    proof.update(predicted=value,predicted_new=float(improve[0])*sn,predicted_teacher=float(improve[1])*st,
                 scale_new=sn,scale_teacher=st)
    return action,proof
