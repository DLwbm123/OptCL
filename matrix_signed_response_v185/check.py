"""Test response and first-order progress against the explicit per-task history."""
import torch
import trial
from geometry import Metric
from lifetime import factor
from exposure import transform
from risk import constrained, exit_statistics, squared_schedule


def audit():
    torch.manual_seed(4365)
    metric = Metric("cpu",torch.float32)
    summary = []
    for m,n in ((5,24),(15,15),(32,7)):
        w = torch.randn(m,n)
        snapshots, moments = [], []
        e, h = torch.zeros_like(w), torch.zeros(n,n)
        old_risk = 0.
        peak = [0.]*5
        active, total = 0, 0
        for j in range(1,8):
            x = torch.randn(n,j+1)
            c = x@x.T
            c /= c.trace()
            snapshots.append(w.clone())
            moments.append(c)
            h += c
            b, log = factor(h,j,.03)
            lam = log["price"]/float(h.trace())
            w0 = w.clone()
            hb, eb = h@b, e@b
            budget = 0.
            for t in range(36):
                g = torch.randn(1,m,n)
                if not t:
                    zero = constrained(torch.zeros_like(g),w[None],w0[None],b[None],hb[None],eb[None],metric)[0]
                    assert not zero.count_nonzero()
                    reset = constrained(g,w[None],w0[None],b[None],hb[None],None,metric)[0]
                    assert (reset-transform(g,b[None],metric)).norm() < 2e-6
                step, probe = constrained(g,w[None],w0[None],b[None],hb[None],eb[None],metric)
                risk = float(((step@h)*step).sum())
                peak[0] = max(peak[0], risk*lam)
                peak[1] = max(peak[1], -float(probe[0,2]))
                assert float((step*g).sum()) > 0 and float(step.norm()) <= 1.00001
                assert 0. <= float(probe[0,3]) <= 1.00002
                assert risk*lam < 1.00002 and probe[0,2] >= -2e-6
                active += int(probe[0,0])
                total += 1
                step_size = .02*(m*n)**.5
                w -= step_size*step[0]
                budget += step_size**2/lam
            local, cross, e = exit_statistics(w,w0,h,e)
            actual = sum(float((((w-u).double()@v.double())*(w-u).double()).sum())
                         for u,v in zip(snapshots,moments))
            direct = sum((w-u)@v for u,v in zip(snapshots,moments))
            peak[2] = max(peak[2], abs(actual-old_risk-local-cross))
            peak[3] = max(peak[3], float((direct-e).norm()))
            peak[4] = max(peak[4], (actual-old_risk)/budget)
            assert abs(actual-old_risk-local-cross)<1.e-5
            assert float((direct-e).norm()) < 1.e-5 and actual-old_risk <= budget+1.e-5
            old_risk = actual
        summary.append(dict(m=m,n=n,active=active,steps=total,step_ratio=peak[0],violation=peak[1],
                            risk_error=peak[2],history_error=peak[3],endpoint_ratio=peak[4]))
    assert abs(squared_schedule([(0,.1),(5,.05),(7,.025)],6,dict(rate=.1,target=1.))-5.25)<1e-8
    return summary


def coherence():
    """Hold the gradient law fixed. Vary the amount of common motion."""
    n, m, steps = 48, 16, 96
    torch.manual_seed(80306)
    metric = Metric("cpu",torch.float32)
    x = torch.randn(n,n)
    h = x@x.T
    h /= h.trace()
    b, log = factor(h,1,.03)
    hb = h@b
    ref = torch.randn(1,m,n)
    noise = torch.randn(steps,1,m,n)
    records = []
    for alpha in (0., .25, .75, 1.):
        gradients = alpha**.5*ref+(1-alpha)**.5*noise
        start = torch.zeros_like(ref)
        a, y = start.clone(), start.clone()
        actual, nominal, changes = 0., 0., 0
        for g in gradients:
            shift = transform(g,b[None],metric)
            d, probe = constrained(g,y,start,b[None],hb[None],None,metric)
            assert float((d*g).sum()) >= -1.e-5
            a -= shift
            y -= d
            nominal += float((shift*g).sum())
            actual += float((d*g).sum())
            changes += int(probe[0,0])
        plain, limited = (float(((z@h)*z).sum()) for z in (a,y))
        records.append(dict(coherent=alpha, steps=steps, active=changes, base_risk=plain,
                            limited_risk=limited, bound=steps/log["price"], ratio=limited/plain,
                            work_retained=actual/nominal))
        assert limited <= steps/log["price"]+1e-5
    return records


if __name__ == "__main__":
    import json
    print(json.dumps(dict(synthetic=audit(), coherence=coherence()), indent=2))
