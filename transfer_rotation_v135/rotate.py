"""All rotations act on the cumulative matrix displacement, never the raw weights."""
import math
import torch


def pair_axis(n, gen, device):
    idx = torch.randperm(n, generator=gen)[:2*(n//2)].to(device)
    random = (2*torch.randint(2,(n//2,),generator=gen)-1).to(device)
    return idx[::2], idx[1::2], random


def directions(d, gradients, gen):
    axes = []
    for x, transposed in ((d,False),(d.T,True)):
        a,b,rand = pair_axis(len(x), gen, d.device)
        signs = {"random":rand}
        for label,g in gradients.items():
            y = g.T if transposed else g
            # d/dt <g,Q(t)x> at zero, evaluated separately in every plane.
            slope = (y[b]*x[a]-y[a]*x[b]).sum(1)
            signs[label] = torch.where(slope==0,rand,-slope.sign())
        axes.append((a,b,signs))
    return axes


def turn(x, axis, label, angle):
    a,b,signs = axis
    c = math.cos(angle)
    s = signs[label].to(x.dtype)[:,None]*math.sin(angle)
    v,w = x[a],x[b]
    out = x.clone(memory_format=torch.contiguous_format)
    out[a] = c*v - s*w
    out[b] = s*v + c*w
    return out


def transform(x, axes, label, side, angle, undo=False):
    assert side in ("left","right","both")
    q = math.radians(angle)/math.sqrt(2 if side=="both" else 1)
    if undo:
        q = -q
    if side != "right":
        x = turn(x, axes[0], label, q)
    if side != "left":
        x = turn(x.T, axes[1], label, q).T
    return x


@torch.no_grad()
def apply(matrices, axes, label, side, angle, tolerance):
    # On images the leaf is the weight itself. In language it is an additive
    # correction to the trained adapter, so the reference is minus D.
    diagnostics = []
    for (leaf, start, d), basis in zip(matrices, axes):
        w = leaf.view_as(d)
        ref = transform(d.double(),basis,label,side,angle)
        w.copy_(start.double()+ref)
        actual = w.double() - start.double()
        size = d.double().norm()
        back = transform(actual,basis,label,side,angle,undo=True)
        diagnostics.append(torch.stack((
            (actual-ref).norm()/size,
            (back-d.double()).norm()/size,
            (actual-d.double()).norm()/size,
            (actual.norm()/size-1).abs())))
    cert = torch.stack(diagnostics)
    assert torch.isfinite(cert).all() and cert[:,2].min()>0
    assert cert[:,[0,1,3]].max() < tolerance
    return dict(spectrum=float(cert[:,0].max()),inverse=float(cert[:,1].max()),
                distance=float(cert[:,2].mean()),min_distance=float(cert[:,2].min()),
                max_distance=float(cert[:,2].max()),fro=float(cert[:,3].max()))
