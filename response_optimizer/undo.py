"""An approximate deployed endpoint with a bit-exact inverse for the long-term weights.

The decoder gets *only* the live tensor and the undo record. All neighbour tests must
use the same FP32 add/sub semantics on both sides. Run in eager mode.
"""
from typing import NamedTuple
import torch
from torch.nn import functional as F

WIDTH=256


class Undo(NamedTuple):
    scale:torch.Tensor
    bits:torch.Tensor
    rows:torch.Tensor
    second:torch.Tensor
    extra:torch.Tensor


def blocks(x):
    return F.pad(x.flatten(),(0,-x.numel()%WIDTH)).view(-1,WIDTH)


def pack(b):
    assert b.dtype==torch.bool and b.size(1)==WIDTH
    shifts=torch.arange(8,device=b.device,dtype=torch.uint8)
    return (b.view(-1,WIDTH//8,8).byte()<<shifts).sum(-1,dtype=torch.uint8)


def unpack(buf):
    shifts=torch.arange(8,device=buf.device,dtype=torch.uint8)
    return ((buf[:,:,None]>>shifts)&1).view(-1,WIDTH).bool()


def same(x,y):
    return x.view(torch.int32)==y.view(torch.int32)


def adjacent(x,s):
    """Keep only mutually round-tripping edges of the rounded +/- s maps."""
    add=x+s
    sub=x-s
    up=(add>x)&torch.isfinite(add)&same(add-s,x)
    down=(sub<x)&torch.isfinite(sub)&same(sub+s,x)
    return add,sub,up,down


def squared(x,y):
    return (x.double()-y.double()).square().sum(1)


def plane(x,target,before,tail):
    scale=(target-x).abs().mean(1,keepdim=True)
    if tail:
        scale[-1]=(target[-1,:tail]-x[-1,:tail]).abs().mean()
    plus,minus,up,down=adjacent(x,scale)
    # A missing neighbour creates a free incoming code for the self-loop.
    hi=torch.where(up,plus,x)
    lo=torch.where(down,minus,x)
    positive=(hi.double()-target.double()).abs()<=(lo.double()-target.double()).abs()
    value=torch.where(positive,hi,lo)
    if tail:
        value[-1,tail:]=0
    reverse_add=torch.where(positive,~up,down)
    cost=squared(value,target)
    take=(cost<before)[:,None]
    scale=torch.where(take,scale,0.)
    return torch.where(take,value,x),scale,reverse_add,torch.minimum(cost,before)


def rewind(x,scale,bits):
    plus,minus,up,down=adjacent(x,scale)
    back=unpack(bits)
    return torch.where(back&up,plus,torch.where((~back)&down,minus,x))


@torch.no_grad()
def restore(live,code):
    z=blocks(live)
    if code.rows.numel():
        idx=code.rows.long()
        undone=rewind(z.index_select(0,idx),code.second,code.extra)
        z.index_copy_(0,idx,undone)
    old=rewind(z,code.scale,code.bits)
    return old.flatten()[:live.numel()].view_as(live)


def storage(n,mode):
    count=(n+WIDTH-1)//WIDTH
    return count*(4+WIDTH//8)+(0 if mode=="single" else count//4*(8+WIDTH//8))


@torch.no_grad()
def encode(base,full,mode="selected"):
    if (base.dtype!=torch.float32 or full.dtype!=torch.float32 or base.shape!=full.shape
        or base.device!=full.device or not base.numel() or mode not in ("selected","single","uniform")):
        raise ValueError("matching finite FP32 maps and a supported mode required")
    x,t=blocks(base),blocks(full)
    if not torch.isfinite(x).all() or not torch.isfinite(t).all():
        raise ArithmeticError("non-finite weights")
    initial=squared(x,t)
    tail=base.numel()%WIDTH
    first,scale,bits,cost=plane(x,t,initial,tail)
    count=len(first)//4
    fixed=torch.arange(count,device=x.device)*4
    if mode!="single" and count:
        second,s2,b2,cost2=plane(first,t,cost,tail)
        gain=cost-cost2
        best=torch.argsort(gain,descending=True,stable=True)[:count]
        idx=best if mode=="selected" else fixed
        live=first.clone()
        live.index_copy_(0,idx,second.index_select(0,idx))
        first_saved=gain[best].sum()
        fixed_saved=gain[fixed].sum()
        extra_scale=s2.index_select(0,idx)
        extra_bits=pack(b2.index_select(0,idx))
    else:
        live=first
        idx=fixed[:0]
        first_saved=fixed_saved=initial.new_zeros(())
        extra_scale=scale.new_empty(0,1)
        extra_bits=torch.empty(0,WIDTH//8,device=x.device,dtype=torch.uint8)
    code=Undo(scale.contiguous(),pack(bits),idx.to(torch.int32).contiguous(),extra_scale,extra_bits)
    actual=sum(v.untyped_storage().nbytes() for v in code)
    if actual!=storage(base.numel(),mode):
        raise ArithmeticError("hidden storage")
    result=live.flatten()[:base.numel()].view_as(base)
    # No persistent reference copy is needed after this verification.
    if not same(restore(result,code),base).all():
        raise ArithmeticError("inverse did not restore all bits")
    final=squared(blocks(result),t)
    # Diagnostic only. Ordinary signs cannot always be undone by subtracting the shift.
    magnitude=(t-x).abs().mean(1,keepdim=True)
    if tail:
        magnitude[-1]=(t[-1,:tail]-x[-1,:tail]).abs().mean()
    offset=torch.where(t>=x,magnitude,-magnitude)
    naive=x+offset
    relevant=(~same(naive-offset,x)).flatten()[:base.numel()]
    ds=(live.double()-x.double()).flatten()[:base.numel()]
    dt=(t.double()-x.double()).flatten()[:base.numel()]
    stats=torch.stack((initial.sum(),cost.sum(),final.sum(),first_saved,fixed_saved,
                       (ds*dt).sum(),ds.square().sum(),relevant.sum().double(),
                       squared(naive.flatten()[:base.numel()].view(1,-1),
                               full.reshape(1,-1)).sum())).tolist()
    diagnostics=dict(zip(("energy","one","distortion","best_gain","uniform_gain","dot",
                          "written","naive_wrong","naive_distortion"),stats))
    diagnostics.update(bytes=actual,n=base.numel(),restored=True)
    return result,code,diagnostics
