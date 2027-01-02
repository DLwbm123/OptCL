"""Diagnostic only. Compare the same final model with two upstream batch packings."""
import torch
from torch.utils.data import DataLoader


@torch.inference_mode()
def audit(run,pad=False):
    """Only aggregate counts and floating-point errors leave this function."""
    task,model=run.task,run.model
    width=next(model.head.parameters()).shape[0]
    device=next(model.parameters()).device
    assert device.type=="cuda" and len(run.stages)==4
    model.eval()

    def read(ds):
        values,labels=[],[]
        for x,y in DataLoader(ds,batch_size=256,shuffle=False,num_workers=0):
            inputs=x.to(device)
            if pad and len(inputs)<256:
                inputs=torch.cat((inputs,inputs.new_zeros((256-len(inputs),*inputs.shape[1:]))))
            z=model(inputs)[:len(y)]
            assert z.dtype==torch.float32 and z.shape==(len(y),width)
            values.append(z)
            labels.append(y.to(device))
        return torch.cat(values),torch.cat(labels)

    base=task._test_dataset
    n=len(base)
    intervals=[]
    # The two views use the very same cached evaluation examples, in different batches.
    scores=torch.empty(n,width,device=device)
    truth=torch.empty(n,dtype=torch.long,device=device)
    sizes=torch.empty_like(truth)
    parts=[]
    for ds in task._task_test_datasets:
        assert ds.dataset is base
        ids=[int(v) for v in ds.indices]
        intervals.extend(ids)
        i=torch.tensor(ids,device=device,dtype=torch.long)
        z,y=read(ds)
        scores[i]=z
        truth[i]=y
        sizes[i]=256
        if len(ds)%256:
            sizes[i[-(len(ds)%256):]]=len(ds)%256
        parts.append(int((z.argmax(dim=1)==y).sum()))
    assert sorted(intervals)==list(range(n))
    full,targets=read(base)
    assert torch.equal(truth,targets)
    assert torch.isfinite(scores).all() and torch.isfinite(full).all()
    joint_sizes=torch.full_like(sizes,256)
    if n%256:
        joint_sizes[-(n%256):]=n%256
    if pad:
        sizes.fill_(256)
        joint_sizes.fill_(256)
    left,right=scores.argmax(1),full.argmax(1)
    flip=left!=right
    gain=(left!=truth)&(right==truth)
    loss=(left==truth)&(right!=truth)
    delta=(scores-full).abs().amax(1)
    top=scores.topk(2,dim=1).values
    margin=top[:,0]-top[:,1]
    excess=margin-2*delta
    def flipped_max(v):
        return float(v[flip].max()) if bool(flip.any()) else 0.
    return dict(n=n,split_hits=parts,combined_hits=int((right==truth).sum()),
                changed_predictions=int(flip.sum()),gains=int(gain.sum()),losses=int(loss.sum()),
                changed_batch_sizes=int(((sizes!=joint_sizes)&flip).sum()),
                max_logit_error=float(delta.max()),max_abs_logit=float(scores.abs().max()),
                max_flip_margin=flipped_max(margin),max_flip_excess=flipped_max(excess))
