"""Link the allowed relative vector step to the realized joint matrix step."""
import math
import torch


def fraction(step, nominal):
    return (step/nominal).clamp(0,1)


@torch.no_grad()
def attach(op):
    """Reuse the original proposal on all matrices, including its warmup."""
    matrices = [p for group in op.groups for p in group]
    root = math.sqrt(sum(x.numel() for x in matrices))
    vectors,op.vectors = op.vectors,[]
    assert vectors and all(p.ndim==1 for p in vectors)
    previous = op.kernel
    stats = op.total.new_zeros(6)
    limits = op.total.new_tensor([1.,0.])
    start = torch.cat([p.detach() for p in vectors])

    def step():
        initial = op.total[0].clone()
        previous()
        actual = op.total[0]-initial
        nominal = root*op.plan["target"]*op.rate/op.plan["rate"]
        ratio = fraction(actual,nominal)
        vector = torch.cat([p.grad for p in vectors])*op.vector_rate
        before = torch.cat(vectors)
        moved = before+vector*ratio.to(before.dtype)
        for p,u in zip(vectors,moved.split([p.numel() for p in vectors]),strict=True):
            p.copy_(u)
        applied = moved-before
        work = (applied*vector).sum().double()
        violation = (applied-vector*ratio.to(vector.dtype)).abs().amax().double()
        stats.add_(torch.stack([ratio,actual,vector.norm().double(),applied.norm().double(),
                                work,violation]))
        limits[0].copy_(torch.minimum(limits[0],ratio))
        limits[1].copy_(torch.maximum(limits[1],ratio))

    def report():
        z = {k:float(v) for k,v in zip(
            ("fraction","actual","vector_before","vector_after","work","roundoff"),
            (stats/op.calls).tolist(),strict=True)}
        z["min"],z["max"] = limits.tolist()
        z["vector_net"] = float((torch.cat(vectors)-start).norm())
        assert 0 <= z["min"] <= z["max"] <= 1. and z["work"]>=-1e-10
        assert z["roundoff"] < 1.e-5 and z["vector_after"]<=z["vector_before"]+1.e-5
        assert abs(z["actual"]-float(op.total[0]/op.calls))<1.e-8
        return z

    op.kernel = step
    return report
