"""Bounded work tiles for the selected reversible endpoint in undo.py.

The logical tensor is the concatenation of all parameters in order. A tile may
straddle layers. The target is a disposable copy, reused for second endpoints.
"""
from itertools import chain

import torch
from .undo import WIDTH, Undo, blocks, pack, plane, rewind, same, squared, storage


def views(items, size):
    # A single flat map per input, split without padding or resetting at layer boundaries.
    part = []
    used = 0
    for item in items:
        p = item.view(-1)
        while p.numel():
            n = min(p.numel(), size-used)
            part.append(p[:n])
            p = p[n:]
            used += n
            if used == size:
                yield part
                used = 0
                part = []
    if part:
        yield part


def write(out, value):
    offset = 0
    for p in out:
        p.copy_(value[offset:offset+p.numel()])
        offset += p.numel()


def layout(lists, tile):
    if not isinstance(tile, int) or tile <= 0 or not lists or not lists[0]:
        raise ValueError("choose a positive number of whole blocks")
    dev = lists[0][0].device
    n = sum(p.numel() for p in lists[0])
    if n == 0 or any(sum(p.numel() for p in seq) != n for seq in lists):
        raise ValueError("nonempty maps of equal length required")
    tensors = list(chain.from_iterable(lists))
    if not all(p.device == dev and p.is_contiguous() and p.dtype == torch.float32 for p in tensors):
        raise ValueError("expected contiguous FP32 maps on one device")
    # Silent partial aliasing could destroy a subsequent input tile.
    spans = sorted((p.data_ptr(), p.data_ptr()+p.nbytes) for p in tensors if p.numel())
    if any(left[1] > right[0] for left,right in zip(spans,spans[1:])):
        raise ValueError("use disjoint maps")
    return n,dev,(n+WIDTH-1)//WIDTH


@torch.no_grad()
def selected_into(live, base, target, tile=1024):
    """Write first endpoints into live and recycle target for the second plane.

    The caller owns all three maps and discards target. No state depends on the
    tile count. Do not deploy until the returned record has passed verify().
    """
    n,dev,count = layout((live,base,target),tile)
    size = tile*WIDTH
    s1,s2 = (torch.empty(count,1,dtype=torch.float32,device=dev) for _ in range(2))
    b1,b2 = (torch.empty(count,WIDTH//8,dtype=torch.uint8,device=dev) for _ in range(2))
    energy = torch.empty(3,count,dtype=torch.float64,device=dev)
    for i,(out,old,want) in enumerate(zip(views(live,size),views(base,size),views(target,size))):
        rows = slice(i*tile,min((i+1)*tile,count))
        valid = min(n-i*size,size)
        x = blocks(torch.cat(old))
        t = blocks(torch.cat(want))
        e0 = squared(x,t)
        y,sy,by,e1 = plane(x,t,e0,valid%WIDTH)
        z,sz,bz,e2 = plane(y,t,e1,valid%WIDTH)
        s1[rows].copy_(sy)
        s2[rows].copy_(sz)
        b1[rows].copy_(pack(by))
        b2[rows].copy_(pack(bz))
        energy[0,rows].copy_(e0)
        energy[1,rows].copy_(e1)
        energy[2,rows].copy_(e2)
        write(out,y.flatten())
        write(want,z.flatten())
        del x,t,y,z,sy,sz,by,bz,e0,e1,e2
    if not torch.isfinite(energy).all():
        raise ArithmeticError("non-finite energy, discard scratch and restore base")
    gain = energy[1]-energy[2]
    top = torch.argsort(gain,descending=True,stable=True)[:count//4]
    mask = torch.zeros(count,dtype=torch.bool,device=dev)
    mask.index_fill_(0,top,True)
    for i,(out,second) in enumerate(zip(views(live,size),views(target,size))):
        choose = mask[i*tile:(i+1)*tile,None]
        z = torch.where(choose,blocks(torch.cat(second)),blocks(torch.cat(out)))
        write(out,z.flatten())
    code = Undo(s1,b1,top.to(torch.int32).contiguous(),s2.index_select(0,top),b2.index_select(0,top))
    allocated = sum(t.untyped_storage().nbytes() for t in code)
    if allocated != storage(n,"selected"):
        raise ArithmeticError("hidden undo storage")
    vals = torch.stack([energy[0].sum(),energy[1].sum(),gain[top].sum(),
                        torch.where(mask,energy[2],energy[1]).sum()]).tolist()
    return code,dict(n=n,bytes=allocated,energy=vals[0],one=vals[1],best_gain=vals[2],
                     distortion=vals[3],tiles=(count+tile-1)//tile)


def decode(live,code,count,tile):
    # Missing second planes have zero scale, which is an exact identity even on signed zeros.
    if code.scale.shape != (count,1) or code.rows.numel() != count//4:
        raise ValueError("incompatible selected record")
    s = torch.zeros_like(code.scale)
    bits = torch.zeros_like(code.bits)
    idx = code.rows.long()
    s.index_copy_(0,idx,code.second)
    bits.index_copy_(0,idx,code.extra)
    for i,out in enumerate(views(live,tile*WIDTH)):
        r = slice(i*tile,(i+1)*tile)
        x = torch.cat(out)
        y = rewind(blocks(x),s[r],bits[r])
        old = rewind(y,code.scale[r],code.bits[r])
        yield out,old.flatten()[:x.numel()]


@torch.no_grad()
def verify(live,code,base,tile=1024):
    """Decode from live and code only, comparing the result with the retained base."""
    _,_,count = layout((live,base),tile)
    checks = [same(val,torch.cat(old)).all() for (_,val),old in
              zip(decode(live,code,count,tile),views(base,tile*WIDTH))]
    return bool(torch.stack(checks).all())


@torch.no_grad()
def restore_into(live,code,tile=1024):
    """Replace the deployed weights in place by the bit-exact long-term weights."""
    _,_,count = layout((live,),tile)
    for out,val in decode(live,code,count,tile):
        write(out,val)
