"""Ordered hybrid secants for the ResNet-18 implementation."""
import torch
from torch.nn import functional as F
from .step import contrast, transfer, factor
from .qp import allocate


def group(name):
    if name.startswith("layer4."):
        return 0
    if name.startswith("layer3."):
        return 1
    return 2


class BlockStep:
    @torch.no_grad()
    def __init__(self, model, capture, fixed=None, risk=True):
        self.model, self.fixed, self.risk = model, fixed, risk
        self.anchor = [(p, p.detach().clone(), group(name)) for name, p in model.named_parameters()
                       if not name.startswith("fc.")]
        if fixed is not None:
            return
        self.first, self.second = [], []
        hooks = [m.register_forward_pre_hook(lambda _, x, dest=dest: dest.append(x[0].detach().clone()))
                 for m, dest in ((model.layer3, self.first), (model.layer4, self.second))]
        try:
            self.x, _ = capture()
        finally:
            for hook in hooks:
                hook.remove()
        self.mean, self.design, self.reg, mat = factor(self.x.double())
        self.factor = torch.linalg.cholesky(mat)

    @torch.no_grad()
    def proposal(self, candidate):
        m = self.model
        last, middle = [], []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for x, y in zip(self.first, self.second):
                last.append(m.avgpool(m.layer4(y)).flatten(1).float())
                middle.append(m.avgpool(m.layer4(m.layer3(x))).flatten(1).float())
        return [self.x, torch.cat(last), torch.cat(middle), candidate]

    @torch.no_grad()
    def allocation(self, points):
        return allocate(points, self.model.fc.weight, self, "memory" if self.risk else "coupled")

    @torch.no_grad()
    def commit(self, candidate, logits, measure, points):
        m = self.model
        if self.fixed is None:
            a, expectation, log = self.allocation(points)
        else:
            a, expectation, log = self.fixed, None, {"a": list(self.fixed)}
        for p, p0, j in self.anchor:
            p.lerp_(p0, 1.-float(a[j]))
        x = measure()
        target = contrast(logits[:, -10:])
        w, b = transfer(x, target)
        m.fc.weight[-10:].copy_(w)
        m.fc.bias[-10:].copy_(b)
        log["fit"] = float((F.linear(x, w, b)-target).norm()/target.norm().clamp_min(1.e-8))
        if expectation is not None:
            log["nonlinear"] = float((x-expectation).norm()/(candidate-self.x).norm().clamp_min(1.e-8))
        return x, log
