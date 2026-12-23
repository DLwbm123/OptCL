"""Check against the unchanged implementation and audit controls after writeback."""
import torch
from study import validate,DirectionMetric
from matrix_transfer_context_v265.optimizer import AdaptiveMetric
from matrix_direction_v243.optimizer import matched


def test():
    torch.set_num_threads(1)
    torch.manual_seed(418)
    p=validate()
    options=p["parameters"]
    bases=[torch.randn(13,12),torch.randn(31,7)*.2,torch.randn(7,20),
           torch.ones(1,7)*.1,torch.ones(13)]
    bases[0][:]=torch.randn(1,12)*.24
    bases[1][:]=torch.randn(1,7)*.04
    bases[2][:]=torch.randn(1,20)*.2
    w={k:[torch.nn.Parameter(x.clone()) for x in bases] for k in [*p["controls"],"source"]}
    variants={k:DirectionMetric(w[k],rule=k,seed=496361,lr=.1,**options) for k in p["controls"]}
    variants["source"]=AdaptiveMetric(w["source"],lr=.1,**options)
    for epoch in range(3):
        for step in range(67):
            gradient=[torch.randn_like(x)*.03+.05 for x in bases]
            if step in (0,48):
                gradient[-2].zero_()
            for k,op in variants.items():
                for param,grad in zip(w[k],gradient,strict=True):
                    param.grad=grad
                state=torch.get_rng_state()
                op.step()
                assert torch.equal(state,torch.get_rng_state())
                if k!="true" and (not epoch or k=="source"):
                    assert all(torch.equal(a,b) for a,b in zip(w[k],w["true"],strict=True))
        for k,op in variants.items():
            info=op.finish_task()
            if not epoch or k=="source":
                continue
            s=info["direction"]
            assert s["blocks_updated"]==4*67 and s["zero_gradient"]==2
            assert (s["changed_sq"]==0)==(k=="true")
            assert all(s[key]>0 for key in ("proposal_change_sq","random_change_sq","endpoint_change_sq"))
            print(epoch,k,*[round(s[name],10) for name in ("length_error","work_error","spectrum_error","changed_sq")])
    x=torch.randn(16,13,dtype=torch.float64)
    g=torch.randn_like(x)
    y=torch.randn_like(x)
    for n in (g,g*0):
        step,bad=matched(y,x,n)
        assert not bad
        assert float((step.norm()-x.norm()).abs())<1.e-12
        assert float(((step-x)*n).sum().abs())<1.e-12
    z,bad=matched(g,x,g)
    assert bad and torch.equal(x,z)
    print("original steps, shared initial path, fallback and matching verified")


if __name__=="__main__":
    test()
