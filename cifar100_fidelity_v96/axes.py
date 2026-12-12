"""Averaging patches is linear, so image-sized tensors are reduced before unfolding."""
import torch
from torch.nn import functional as F


def moments(layer,x,assignment):
    sums=(assignment@x.to(assignment.dtype).flatten(1)).reshape(len(assignment),*x.shape[1:])
    return F.unfold(sums,layer.kernel_size,layer.dilation,layer.padding,layer.stride).mean(2).T


@torch.no_grad()
def collect(model,loader,labels,shuffle=None):
    ids=labels%10
    if shuffle is not None:
        rng=torch.Generator(device=ids.device).manual_seed(shuffle)
        ids=ids[torch.randperm(len(ids),device=ids.device,generator=rng)]
    assignment=F.one_hot(ids,10).T.float()
    assignment/=assignment.sum(1,keepdims=True)
    layers=[m for m in model.modules() if isinstance(m,torch.nn.Conv2d)]
    sums={}
    def sample(m,v):
        with torch.autocast("cuda",enabled=False):
            u=moments(m,v[0],hot)
            if m not in sums:
                sums[m]=u
            else:
                sums[m].add_(u)
    handles=[m.register_forward_pre_hook(sample) for m in layers]
    j=0
    try:
        model.eval()
        with torch.autocast("cuda",dtype=torch.bfloat16):
            for x,_ in loader():
                hot=assignment[:,j:j+len(x)]
                model(x)
                j+=len(x)
    finally:
        for h in handles:
            h.remove()
    assert j==len(ids) and len(sums)==len(layers)
    return {m.weight:sums[m].double() for m in layers}
