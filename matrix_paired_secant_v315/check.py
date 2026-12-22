"""Dense projections, explicit weighted windows, lost-curvature cases and recovery."""
from copy import deepcopy
import torch
from optimizer import SecantMetric,AdaptiveMetric,blend,trust,difference

torch.manual_seed(44122)
torch.set_num_threads(1)

def draw(*dims):
    return torch.randn(*dims,dtype=torch.double)

worst=0.
for i in range(144):
    m,n,k=(3,16,2) if i%2 else (19,4,3)
    f=draw(m,k).float()
    g=draw(m,n)
    if i%3==0:
        g=g[:,:1]@g[:1]
    if i%5==0:
        f[:,1]=f[:,0]
    if i%10==0:
        f.zero_()
    u=draw(()).sigmoid() if i%7 else g.new_ones(())
    z,t=blend(f,g,u)
    a=f.double()
    b=z.double()
    q=(1.-u)*a@a.T+u*a.square().sum()*g@g.T/g.square().sum()
    vals,_=torch.linalg.eigh(q)
    exact=vals[:-k].square().sum()+vals[:-k].sum().square()/k
    gap=((q-b@b.T).square().sum()-exact).abs()/a.square().sum().square().clamp_min(1.e-30)
    worst=max(worst,float(gap))
    assert gap<1.e-5 and t[-1]<1.e-5 and t[-2]<1.e-5
print("fixed-trace full dense optimum",144,worst)

for i in range(48):
    m,n=4,5
    s=draw(m*n)
    a=draw(m*n,7)
    h=a@a.T
    g=h@s
    b=g[:,None]@g[None,:]/(s@g)
    assert torch.linalg.eigvalsh(h-b).min()>-1.e-10
    assert (b@s-g).norm()<1.e-10
    x=s.reshape(1,m,n).repeat(2,1,1)
    y=g.reshape(1,m,n).repeat(2,1,1)
    assert abs(float(trust(x,y)[0])-1.)<1.e-10
    y[0].neg_()
    assert not trust(x,y)[0]
print("positive secants and reversed sign",48)

steps=reloads=nonzero=0
for dtype in (torch.float32,torch.float64):
    for enable in (False,True):
        p=torch.nn.Parameter(draw(10,20).to(dtype))
        q=deepcopy(p)
        b=deepcopy(p)
        opts=dict(span=4,prior=0.,condition=True)
        a=SecantMetric([p],secants=enable,**opts)
        c=SecantMetric([q],secants=enable,**opts)
        ref=AdaptiveMetric([b],**opts)
        target=draw(10,20).to(dtype)
        for stage,length in enumerate((3,22,31,25)):
            samples=[]
            for it in range(length):
                p.grad=p.detach()-target+.001*torch.randn_like(p)
                q.grad=p.grad.clone()
                b.grad=p.grad.clone()
                samples.append(torch.stack((p.detach().clone(),p.grad.clone())))
                a.step()
                c.step()
                ref.step()
                assert torch.equal(p,q)
                if stage<=1 or not enable:
                    assert torch.equal(p,b)
                if it==1:
                    state=deepcopy(a.state_dict())
                    a=SecantMetric([p])
                    a.load_state_dict(state)
                    reloads+=1
                steps+=1
            if length>10 and enable:
                for j,name in enumerate(("pos","grad")):
                    dx=difference(a.state[p],name)
                    for f in range(2):
                        block=torch.stack(samples[f::2])[:,j].double()
                        w=(.6**torch.arange(len(block)-5,-1,-1,dtype=torch.double))
                        actual=(block[4:]*w[:,None,None]).sum(0)/w.sum()-block[:4].mean(0)
                        assert (dx[f]-actual).norm()<1.e-5
            stats=a.finish_task()
            c.finish_task()
            other=ref.finish_task()
            assert stats["history_bytes"]==other["history_bytes"]
            if enable:
                for row in stats["secants"]:
                    vals=dict(zip(stats["secant_fields"],row,strict=True))
                    if length<8:
                        assert vals["ready"]==vals["weight"]==0.
                    nonzero+=int(vals["weight"]>0.)
            state=deepcopy(a.state_dict())
            a=SecantMetric([p])
            a.load_state_dict(state)
            reloads+=1
assert nonzero>=4
print("online steps, mid and boundary restores, active",steps,reloads,nonzero)
