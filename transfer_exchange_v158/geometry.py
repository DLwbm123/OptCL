import torch


def exact_plane_gains(costs,w,signals):
    """Plane writes are disjoint even after rounding each FP32 weight."""
    axes=costs.axes
    step=[w+axes.change(x).float()-w for x in (costs.cap,-costs.cap)]
    def gain(g):
        a,b=[torch.cat([-(u.double()*v.double()).sum((1,2))
                        for u,v in zip(axes.pairs(g),axes.pairs(change))]) for change in step]
        return torch.stack([torch.zeros_like(a),a,b],1).cpu().numpy()
    return {k:gain(v) for k,v in signals.items() if k!="safe_out"}
