"""Independent reduced feasibility and direction checks, then exercise optimizer transfer."""
import math
from copy import deepcopy
import torch
from optimizer import sphere,project,unit,ResponseSphere,AdaptiveMetric

torch.set_num_threads(1)
torch.manual_seed(39141)
torch.set_default_dtype(torch.float64)
worst,hit,zero,deg=0.,0,0,0
for m,n in ((3,4),(9,7),(4,20)):
    for i in range(80):
        g=torch.randn(m,n)
        d=torch.randn(m,n)
        v=unit(torch.randn(n))
        if i%3==0:
            d=-g+.2*d
        if i%13==0:
            g.zero_()
        if i%17==0:
            d.zero_()
        x,ok,edge,bound=sphere(g,d,v)
        if not ok:
            assert torch.equal(x,d)
            deg+=1
            continue
        # Test a dense grid of strictly smaller projected sizes.
        C=torch.eye(m)-torch.ones(m,m)/m
        P=torch.kron(C,torch.outer(v,v))
        a=P@g.flatten()
        b=g.flatten()-a
        size=(P@x.flatten()).norm()
        assert abs(d.norm()-x.norm())<1.e-10 and abs((g*(x-d)).sum())<1.e-10
        assert abs(size-bound)<1.e-10
        worst=max(worst,float(abs(size-bound)))
        if edge:
            hit+=1
            t=torch.linspace(0.,.99999,1024)*size
            maxval=t*a.norm()+(d.square().sum()-t.square()).sqrt()*b.norm()
            assert maxval.max()<=abs((g*d).sum())+1.e-11
        else:
            assert size<1.e-9
            zero+=1
            ref=d.flatten()-P@d.flatten()
            normal=unit(b)
            tangent=ref-(ref@normal)*normal
            assert abs(float(unit(x.flatten()-(x.flatten()@normal)*normal)@unit(tangent))-1.)<1.e-9
assert hit and zero and deg
print("240 systems",hit,zero,deg,worst)

steps,used=0,0
for dtype in (torch.float32,torch.float64):
    for mode in ("off","main","absent","ambiguous"):
        net=torch.nn.Linear(32,10,bias=mode!="absent",dtype=dtype)
        if mode=="ambiguous":
            net.register_parameter("extra",torch.nn.Parameter(torch.zeros(10,dtype=dtype)))
        ref=deepcopy(net)
        op=ResponseSphere(net.parameters(),steer=mode!="off",condition=True,coefficient=.5)
        standard=AdaptiveMetric(ref.parameters(),condition=True,coefficient=.5)
        for stage in range(3):
            for t in range(21):
                x=torch.randn(9,32,dtype=dtype)+.8
                y=torch.randint(10,(len(x),))
                for model,opt in ((net,op),(ref,standard)):
                    opt.zero_grad()
                    torch.nn.functional.cross_entropy(model(x),y).backward()
                    opt.step()
                if mode!="main" or stage==0:
                    for p,q in zip(net.parameters(),ref.parameters(),strict=True):
                        assert torch.equal(p,q)
                if t==11:
                    other=ResponseSphere(net.parameters())
                    other.load_state_dict(deepcopy(op.state_dict()))
                    op=other
                steps+=1
            a,b=op.finish_task(),standard.finish_task()
            assert a["history_bytes"]==b["history_bytes"]+a["joint_bytes"]
            assert a["min_steps"]==a["steps"]==21
            if mode=="main":
                assert a["joint_bytes"]==33*net.weight.element_size()
                if stage:
                    row,=a["sphere"]
                    assert row[1]==row[2]==row[3]==21
                    used+=int(row[3])
            else:
                assert not a["joint_bytes"] and not a["sphere"]
            assert all("joint" not in s and "estimate" not in s for s in op.state.values())
print(steps,"steps, 24 mid-stage restores,",used,"projected steps")
