"""Upper bound on net classification error increase, plus exact teacher readout on A."""
import torch


def net_losses(initial,current,losses):
    q=losses["boundary"]
    tight=torch.where(q<1.,q.square(),q)
    # Use the strongest overall rival. A tie never receives correction credit.
    old=initial[0].amin(1)
    eligible=~initial[1].all(1)
    margin=current[0].amin(1)
    u=margin.relu()
    scale=old.abs()
    denom=scale+u
    credit=torch.where(eligible,u/torch.where(denom>0,denom,torch.ones_like(u)),torch.zeros_like(u))
    net=tight-credit
    change=initial[1].all(1).double()-current[1].all(1).double()
    assert bool((change<=net).all()) and bool((net<=tight).all()) and bool((tight<=q).all())
    return dict(tight=tight,credit=credit.detach(),net=net)


@torch.no_grad()
def prepare(t,ids,old,examples,measuring):
    parts=[]
    with measuring(t):
        for x,y in examples(t,ids):
            q=t.teacher(x,y).float().index_select(1,old)
            assert (q.sum(1)>0).all()
            parts.append(q/q.sum(1,keepdim=True))
    target=torch.cat(parts)
    assert len(target)==len(ids)
    return old,target


@torch.no_grad()
def teacher_score(target,z,index):
    old,q=target
    return -(q[index:index+len(z)]*z.float().log_softmax(1).index_select(1,old)).sum(1).double()
