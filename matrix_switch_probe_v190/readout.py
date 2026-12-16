"""Isolated endpoint readouts. No optimizer imports this module."""
import torch


def competitors(scores,labels,current):
    """Equal-size adjacent old and new groups. Summarize raw and oracle behavior."""
    a,b = scores.cpu().double(),labels.cpu().long()
    ids = torch.tensor(sorted(current),dtype=torch.long)
    belongs = torch.zeros(a.size(1),dtype=torch.bool)
    belongs[ids] = True
    new = belongs[b]
    old = ~new
    assert new.sum()==old.sum()
    outside = torch.arange(a.size(1))[~belongs]
    top_in,i = a[:,ids].max(1)
    top_out,j = a[:,outside].max(1)
    diff = top_in-top_out
    n = int(new.sum())
    ok = a.argmax(1)==b
    recover_old = (outside[j]==b)&old
    recover_new = (ids[i]==b)&new
    values,rank = diff.unique(sorted=True,return_inverse=True)
    gained = torch.zeros(len(values),dtype=torch.long)
    gained.scatter_add_(0,rank,recover_old.long()-recover_new.long())
    curve = torch.cat([torch.zeros(1,dtype=torch.long),gained.cumsum(0)])+recover_new.sum()
    # A transition at an exactly tied logit may differ by the original class index.
    limit = max(int(curve.max()),int(ok.sum()))/(2*n)
    pairs = diff[new][:,None]-diff[old][None,:]
    auc = ((pairs>0).double()+.5*(pairs==0).double()).mean()
    def avg(x):
        return float(x.double().mean())
    return dict(old=avg(ok[old]),new=avg(ok[new]),raw=avg(ok),pair_bound=limit,
                max_equal_gain=limit-avg(ok),auc=float(auc),
                old_margin=avg(diff[old]),new_margin=avg(diff[new]),
                old_lost_to_new=avg((recover_old&~ok)[old]),old_outside=avg(recover_old[old]),
                old_given_new_mask=avg(belongs[a.argmax(1)][old]),
                new_within=avg(recover_new[new]),n=n)


@torch.no_grad()
def snapshot(model):
    return {n:v.detach().clone() for n,v in model.state_dict().items()}


def interventions(model,start):
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    end = dict(model.state_dict())
    assert end.keys()==start.keys() and len(end)==len(params)+len(buffers)
    matrices = [k for k,v in params.items() if v.ndim>1]
    last = matrices[-1]
    assert params[last].shape==(100,512)
    assert len(matrices)==22
    body = {k for k in matrices if k.startswith("backbone.")}
    readout = {k for k in matrices if k.startswith("head.")}
    assert len(body)==20 and len(readout)==2
    def restore(keys):
        return {k:start[k] for k in keys}
    rows = {}
    for k in matrices:
        w = end[k]
        radius = lambda z:z.reshape(z.shape[0],-1).norm(dim=1)
        ratio = radius(start[k])/radius(w).clamp_min(1.e-12)
        rows[k] = w*ratio.reshape(w.shape[0],*([1]*(w.ndim-1)))
    return dict(observed={},buffers=restore(buffers),vectors=restore([k for k,v in params.items() if v.ndim==1]),
                backbone=restore(body),readout=restore(readout),last=restore([last]),
                row_scale=rows,entry=start)


@torch.no_grad()
def assess(model,task,stage,start,current):
    device = next(model.parameters()).device
    saved = [(p,p.training) for p in model.modules()]
    results = []
    try:
        model.eval()
        with torch.random.fork_rng(devices=[device.index] if device.type=="cuda" else []):
            batches = []
            for i in [stage-2,stage-1]:
                view = task._task_test_datasets[i]
                assert len(view)==500
                for x,y in torch.utils.data.DataLoader(view,batch_size=256,shuffle=False,num_workers=0):
                    batches.append((x.to(device),y.cpu()))
            labels = torch.cat([y for x,y in batches])
            assert int(torch.isin(labels[:500],torch.tensor(current)).sum())==0
            assert torch.isin(labels[500:],torch.tensor(current)).all()
            for key,parts in interventions(model,start).items():
                preds = torch.cat([torch.func.functional_call(model,parts,(x,)).cpu()
                                   for x,_ in batches])
                results.append(dict(restore=key,**competitors(preds,labels,current)))
    finally:
        for module,flag in saved:
            module.training=flag
    return results
