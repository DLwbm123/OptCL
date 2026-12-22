"""Dense verification in native coordinates, including nontrivial constraint activity."""
import torch
from copy import deepcopy
from optimizer import AffineChart,AdaptiveMetric,proxima,certify,join,factor,fit

torch.set_num_threads(1)
torch.manual_seed(19864)
torch.set_default_dtype(torch.float64)
error=[]
active=0
for m,n in ((1,1),(2,4),(8,3),(5,9)):
    for j in range(42):
        g,p=torch.randn(2,m,n)
        b,u=torch.randn(2,m)
        q=torch.randn(n)*2.
        l=torch.randn(m,2)
        r=torch.randn(n,3)
        if j%5==0:
            q.zero_()
        elif j%5==1:
            q.copy_(r[:,0])
        elif j%5==2:
            g.zero_()
            b.zero_()
        elif j%5==3:
            r.zero_()
            l.zero_()
        x,v,dual=proxima(p,u,g,b,q,factor(l,r,q))
        active+=int(dual>0)
        # Build the full native Hessian with cross terms, independently of the solve.
        I=torch.eye(m)
        K=torch.kron(I,q[None,:])
        H=torch.eye(m*n)+torch.kron(l@l.T,torch.eye(n))+torch.kron(I,r@r.T)+2.*K.T@K
        M=torch.cat([torch.cat([H,K.T],1),torch.cat([K,I],1)],0)
        force=torch.cat([p.flatten()+K.T@u,u])
        constraint=torch.cat([g.flatten(),b])
        y=torch.linalg.solve(M,force)
        if constraint@y>0.:
            B=torch.zeros(len(y)+1,len(y)+1)
            B[:-1,:-1]=M
            B[-1,:-1]=constraint
            B[:-1,-1]=constraint
            y=torch.linalg.solve(B,torch.cat([force,torch.zeros(1)]))[:-1]
        gap=(y-torch.cat([x.flatten(),v])).norm()
        error.append(float(gap))
        for sigma in (0.,1.e-5):
            s=x+sigma*torch.randn_like(x)
            t=v+sigma*torch.randn_like(v)
            bound=certify(s,t,p,u,g,b,q,l,r,dual)[0]*join(p,u).norm()
            dist=join(s-x,t-v+(s-x)@q).norm()
            assert dist<=bound+1.e-10
assert max(error)<1.e-10 and 0<active<168
print("Dense independent native KKT and post-write certificate",max(error),active)
for dtype in (torch.float32,torch.float64):
    for kind in ("paired","absent","ambiguous","unrelated"):
        net=torch.nn.Linear(64,8,bias=kind!="absent",dtype=dtype)
        if kind=="ambiguous":
            net.register_parameter("extra",torch.nn.Parameter(torch.randn(8,dtype=dtype)))
        other=deepcopy(net)
        op=AffineChart(net.parameters(),condition=False)
        ref=AdaptiveMetric(other.parameters(),condition=False)
        for stage in range(3):
            for j in range(36):
                x=torch.randn(31,64,dtype=dtype)+.8
                y=torch.randint(8,(31,))
                op.zero_grad()
                torch.nn.functional.cross_entropy(net(x),y).backward()
                if kind=="unrelated":
                    net.bias.grad=torch.randn_like(net.bias)
                for a,b in zip(net.parameters(),other.parameters(),strict=True):
                    b.grad=a.grad
                if j>14:
                    for a,b in zip(net.parameters(),clone.parameters(),strict=True):
                        b.grad=a.grad
                    copy.step()
                op.step()
                ref.step()
                if stage==0 or kind!="paired":
                    assert all(torch.equal(p,q) for p,q in zip(net.parameters(),other.parameters(),strict=True))
                if j==14:
                    clone=deepcopy(net)
                    copy=AffineChart(clone.parameters())
                    copy.load_state_dict(deepcopy(op.state_dict()))
                if j>14:
                    assert all(torch.equal(p,q) for p,q in zip(net.parameters(),clone.parameters(),strict=True))
            a,b=op.finish_task(),ref.finish_task()
            assert a==copy.finish_task()
            assert a["history_bytes"]==b["history_bytes"]+a["chart_bytes"]
            if kind=="paired":
                assert a["chart_bytes"]==net.weight.size(1)*net.weight.element_size()
                if stage:
                    row,=a["chart"]
                    assert row[1]==row[2]==36 and not torch.equal(net.weight,other.weight)
            else:
                assert not a["chart"]
            op=AffineChart(net.parameters())
            op.load_state_dict(deepcopy(copy.state_dict()))
print("864 optimizer steps across three stages, active chart, absent or ambiguous vectors and reloads")
