"""Algebra only, on CPU. Import the frozen step using its original module search path."""
from check import runner
from signed import two_prices,distribute
from history import tr,sq,dot
import torch


def checks():
    torch.manual_seed(811536)
    torch.set_num_threads(1)
    draw=lambda *shape: torch.randn(*shape,dtype=torch.float64)
    orth=lambda *shape: torch.linalg.qr(draw(*shape)).Q
    err=[]
    ncase=0
    batches=0
    for k in [1,3,9]:
        w0=[]
        price=[]
        for m,n,r in [(4,7,2),(7,7,3),(12,19,4),(12,93,8),(48,48,8),(64,128,8)]:
            count=3
            l=orth(k,count,m,r)
            v=orth(k,count,n,r)
            delta=draw(k,count,m,n)
            x=draw(count,m,n)
            g=-x+.01*draw(count,m,n)
            def charges(x,l,v,d):
                return torch.stack(two_prices(x,l,tr(l)@d,v,d@v))
            a=charges(x,l,v,delta)
            # Transform output coordinates, input coordinates and retained bases independently.
            u=orth(count,m,m)
            z=orth(count,n,n)
            s=orth(k,count,r,r)
            t=orth(k,count,r,r)
            order=torch.randperm(k)
            xt=u@x@tr(z)
            b=charges(xt,(u@l@s)[order],(z@v@t)[order],(u@delta@tr(z))[order])
            err.extend([float((a-b).abs().max()),float((dot(g,x)-dot(u@g@tr(z),xt)).abs().max()
                                                      /dot(g,x).abs().max())])
            price.append(a[1].flatten())
            w0.append((-dot(g,x)).flatten())
            ncase+=count
        for fresh in (0,1,4):
            mask=torch.arange(sum(map(len,price))+fresh)<sum(map(len,price))
            w=torch.cat(w0+[draw(fresh).abs()+1.])
            p=torch.cat(price+[w.new_zeros(fresh)])
            permutation=torch.randperm(len(w))
            a,_,_,res=distribute(w,p,mask)
            b,_,_,_=distribute(w[permutation],p[permutation],mask[permutation])
            c,_,_,_=distribute(w,p,mask,pool=True)
            d,_,_,_=distribute(w,p,mask,neutral=True)
            # Between-block uniform coefficient times within-stored coefficient.
            err.extend([float((a[permutation]-b).abs().max()),float(res),float((a-c*d).abs().max())])
            same=distribute(w[mask],p.new_full((int(mask.sum()),),8.),mask[mask])[0]
            err.append(float((same-1).abs().max()))
            batches+=1
    assert max(err)<1e-11
    return dict(matrix_examples=ncase,allocation_examples=batches,maximum_error=max(err))


def counterexample():
    # All the movement is in one left-sensitive coordinate outside the right basis.
    m,n=4,6
    l=torch.eye(m,dtype=torch.float64)[None,None,:,:1]
    v=torch.eye(n,dtype=torch.float64)[None,None,:,:1]
    x=torch.zeros(1,m,n,dtype=torch.float64)
    x[0,0,1]=1
    r=[]
    for dx in [-1.e-8,0.,1.e-8]:
        offset=dx*x.unsqueeze(0)
        _,risk=two_prices(x,l,tr(l)@offset,v,offset@v)
        weights=x.new_ones(2)
        gains=distribute(weights,x.new_tensor([risk.item(),0]),torch.tensor([True,False]))[0]
        increase=sq(offset+x*gains[0])-sq(offset)
        r.append(dict(initial=dx,price=float(risk.item()),existing=float(gains[0]),
                      new=float(gains[1]),energy_change=float(increase.item())))
    assert r[0]["price"]==0 and r[0]["energy_change"]>0 and r[1]["price"]==r[2]["price"]
    assert abs(r[1]["existing"]-5/11)<1e-12
    return r


if __name__=="__main__":
    import json
    print(json.dumps(dict(device="cpu",training=False,**checks(),sign_change=counterexample()),indent=2))
