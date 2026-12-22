"""Check the constrained max-min solution, subspace degeneracy and state ownership."""
from copy import deepcopy
import torch
from optimizer import ResidualGauge,RowDual,residuals,unit
from matrix_joint_direction_v299.optimizer import robust

torch.set_num_threads(1)
torch.manual_seed(77186)
errs=[]
for n in (1,2,10,35):
    for j in range(50):
        old,g=torch.randn(2,n,dtype=torch.float64)
        pair=torch.randn(2,n,dtype=torch.float64)
        pair[1].add_(pair[0])
        if j%5==1:
            g=2.*old
        if j%5==2:
            g.zero_()
        if j%5==3:
            pair[0].copy_(old)
        if j%5==4:
            pair[1].copy_(-pair[0])
        v,a,_,_=residuals(pair,old,g)
        x,_,_=robust(v,g)
        # Use an independently constructed pseudoinverse to restrict both equations.
        K=torch.stack([old,g])
        Q=torch.eye(n,dtype=K.dtype)-torch.linalg.pinv(K)@K
        r=pair-(pair@unit(old))[:,None]*unit(old)
        if (r.norm(dim=1)<=1.e-6*pair.norm(dim=1)).any():
            expected=pair*0.
        else:
            y=r/r.norm(dim=1,keepdim=True)
            expected=((y@Q)*pair.norm(dim=1,keepdim=True))*(y[0]@y[1]).clamp_min(0.)
        lower=min(expected@x)-.5*(x@x)
        errs.extend([float((expected-v).norm()),float((K@x).norm()),abs(float(.5*(x@x)-lower))])
assert max(errs)<1.e-10,max(errs)
print("Dense projection and variational optimality",max(errs))
steps=0
for dtype in (torch.float32,torch.float64):
    for missing in (False,True):
        make=ResidualGauge.factory()
        for stage in range(3):
            model=torch.nn.Linear(128,7,bias=not missing,dtype=dtype)
            twin=deepcopy(model)
            opt=make(model.parameters(),condition=False)
            ref=RowDual(twin.parameters(),condition=False)
            for k in range(37):
                x=torch.randn(16,128,dtype=dtype)+.3
                x[:,stage*16:(stage+1)*16].add_(1.)
                label=torch.randint(7,(16,))
                for net,op in ((model,opt),(twin,ref)):
                    op.zero_grad()
                    torch.nn.functional.cross_entropy(net(x),label).backward()
                    op.step()
                if stage==0 or missing:
                    assert torch.equal(model.weight,twin.weight)
                if k==8:
                    # Reload on an independent stream and verify both the step and next boundary.
                    make2=ResidualGauge.factory()
                    clone=deepcopy(model)
                    copy=make2(clone.parameters(),condition=False)
                    copy.load_state_dict(deepcopy(opt.state_dict()))
                if k>8:
                    copy.zero_grad()
                    torch.nn.functional.cross_entropy(clone(x),label).backward()
                    copy.step()
                    assert torch.equal(model.weight,clone.weight)
                steps+=1
            stats=opt.finish_task()
            assert stats==copy.finish_task()
            assert stats["group_bytes"]==(0 if missing else 8*128)
            assert all("joint" not in s for s in opt.state.values())
            if stage and not missing:
                row,=stats["gauge"]
                assert row[3]==row[4]==37 and row[5]>0 and stats["shared"][0][-1]<.001
                assert not torch.equal(model.weight,twin.weight)
            nxt=make2(model.parameters())
            assert len(nxt.param_groups[0]["bank"])==int(not missing)
            assert not ResidualGauge.factory()(model.parameters()).param_groups[0]["bank"]
print("Reloads, absent vector, first-stage reduction, cross-boundary accounting",steps)
