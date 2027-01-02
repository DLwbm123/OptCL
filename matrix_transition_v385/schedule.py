"""Build the complete stream in the input pipeline, never in the optimizer."""
import numpy as np
from records import train, test, names, orders


def split(book,seed):
    assert len(book["labels"])==65
    rng=np.random.RandomState(seed)
    y=np.full(15588,-1,dtype=np.int64)
    domain=np.full(len(y),-1,dtype=np.int64)
    tr,te=[],[]
    for d,name in enumerate(names):
        rows=np.array(book["index"][name],dtype=np.int64)
        ids,targets=rows.T
        assert len(np.unique(ids))==len(ids) and np.all(domain[ids]<0)
        y[ids]=targets
        domain[ids]=d
        a,b=[],[]
        for c in range(65):
            group=np.flatnonzero(targets==c)
            rng.shuffle(group)
            n=max(1,round(.2*len(group)))
            a.extend(ids[group[n:]])
            b.extend(ids[group[:n]])
        assert len(a)==train[d] and len(b)==test[d]
        tr.append(np.asarray(a))
        te.append(np.asarray(b))
    assert (domain>=0).all() and (y>=0).all() and (y<65).all()
    assert np.array_equal(np.sort(np.concatenate(tr+te)),np.arange(len(y)))
    return y,domain,tr,te


def build(book,seed,o):
    y,domain,tr,te=split(book,seed)
    # A unique occurrence index for each (image, pass). The horizontal flip is
    # fixed for this occurrence across both networks, both arms and all orders.
    total=len(y)
    rng=np.random.RandomState(seed+1000)
    flips=rng.randint(0,2,15*total,dtype=np.uint8)
    seq=list(range(4)) if o<0 else orders[o]
    mixed=[]
    if o<0:
        base=np.concatenate(tr)
        perm=np.concatenate([rng.permutation(base)+e*total for e in range(15)])
    else:
        blocks=[np.concatenate([rng.permutation(x)+e*total for e in range(15)]) for x in tr]
        perm=np.concatenate([blocks[d] for d in seq])
        boundary=0
        for j,(u,v) in enumerate(zip(seq,seq[1:])):
            boundary+=len(blocks[u])
            left,right=round(.1*len(blocks[u])),round(.1*len(blocks[v]))
            zone=perm[boundary-left:boundary+right]
            rng.shuffle(zone)
            labels=domain[zone%total]
            assert set(labels.tolist())=={u,v}
            mixed.append([int((part==d).sum()) for part in (labels[:left],labels[left:]) for d in (u,v)])
    ids=perm%total
    assert len(ids)==186975 and len(np.unique(perm))==len(perm)
    use=np.bincount(ids,minlength=total)
    assert (use[np.concatenate(tr)]==15).all() and (use[np.concatenate(te)]==0).all()
    count=np.bincount(domain[ids],minlength=4).tolist()
    assert count==[15*n for n in train]
    flip=flips[perm].astype(np.bool_)
    meta=dict(order=seq,histogram=count,mixed=mixed,flips=int(flip.sum()),test=test)
    return y,ids,flip,te,meta
