"""Check actual FP32 steps at both modest and extreme representability ratios."""
from study import validate,RealizedMetric
from matrix_domain_writeback_v345.optimizer import choose,errors,AdaptiveMetric
import torch


def main():
    torch.manual_seed(2639)
    torch.set_num_threads(1)
    seen=[0,0,0]
    maximum=0.
    for m,n in ((1,192),(1,7104),(10,512),(13,6)):
        for scale in (1.e-2,1.,20.,100.):
            for j in range(40):
                w=torch.randn(m,n)*scale
                g=torch.randn_like(w)
                if j%7==1:
                    g.zero_()
                x=torch.randn_like(w)*4.e-6
                if j%11==0:
                    x.zero_()
                y=torch.randn_like(w) if j%8 else g
                b=(w+x)-w
                size=x.norm().clamp_min(1.e-20)
                output,bad,revert,_,_=choose(w,x,b,y,g,size)
                action=(w+output)-w
                if bad or revert:
                    assert torch.equal(action,b)
                final=float(errors(action,b,g,size).max())
                maximum=max(maximum,final)
                assert final<.001
                seen[0 if bad else 1 if revert else 2]+=1
    assert all(seen)
    cfg=validate()
    params=[torch.zeros(1,192),torch.randn(10,8)*.1,torch.ones(10)]
    keys=cfg["controls"]+["original"]
    w={k:[torch.nn.Parameter(z.clone()) for z in params] for k in keys}
    opt={k:RealizedMetric(w[k],rule=k,seed=496361,lr=.1,**cfg["parameters"]) for k in keys[:-1]}
    opt["original"]=AdaptiveMetric(w['original'],lr=.1,**cfg["parameters"])
    for epoch in range(3):
        for _ in range(66):
            g=[torch.randn_like(p)*.05+.01 for p in params]
            for key in keys:
                for p,y in zip(w[key],g,strict=True):
                    p.grad=y
                state=torch.get_rng_state()
                opt[key].step()
                assert torch.equal(state,torch.get_rng_state())
                if epoch==0 or key=="original":
                    assert all(torch.equal(p,q) for p,q in zip(w[key],w['true'],strict=True))
        for key in keys:
            s=opt[key].finish_task()
            if key=="original" or epoch==0:
                continue
            assert len(s["realized"])==2 and s["roundoff_pass"]
            assert (s["direction"]["changed_sq"]==0)==(key=="true")
    print("degenerate, rejected, used, peak",*seen,maximum)


if __name__=="__main__":
    main()
