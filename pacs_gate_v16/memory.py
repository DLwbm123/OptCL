"""Low-rank target responses from the current minibatch's ordinary CE backward."""
import torch
from torch import nn


class ResponseBank:
    def __init__(self, module):
        self.module = module
        self.basis = []
        self.targets = []
        self.radii = []
        self.axis = None
        self.estimates = []
        self.admitted = 0
        self.attempts = 0
        self.observe = False
        self.handle = module.register_forward_hook(self.forward)

    @property
    def weight(self):
        return self.module.weight.flatten(1)

    def forward(self, module, args, output):
        if not self.observe or not torch.is_grad_enabled():
            return
        x = args[0].detach()
        x = x.mean((2, 3)) if x.ndim == 4 else x
        output.register_hook(lambda grad: self.measure(x, grad))

    @torch.no_grad()
    def measure(self, x, grad):
        x = x.float()
        if self.axis is None:
            u = x.mean(0)
            for prior in self.basis:
                u = u - prior.dot(u) * prior
            if u.norm().item() < 1e-6:
                return
            self.axis = u / u.norm()
        # Gradient for a spatially uniform output perturbation, undo mean CE.
        g = grad.detach().float() * len(x)
        if g.ndim == 4:
            g = g.sum((2, 3))
        z = x @ self.axis
        anchor = self.weight @ self.axis
        # Fit a one-axis displacement towards local pseudo-targets y - eta*dL/dy.
        # Bound one local target by 5% of the current response scale.
        limit = .05 * anchor.norm().clamp_min(.01)
        eta = limit * z.square().mean().sqrt() / g.square().sum(1).mean().sqrt().clamp_min(1e-8)
        for zg, gg in zip(z.chunk(2), g.chunk(2)):
            corr = -eta * (zg[:, None] * gg).mean(0) / zg.square().mean().clamp_min(1e-8)
            corr *= (limit / corr.norm().clamp_min(1e-8)).clamp(max=1.)
            self.estimates.append(anchor + corr)
        if len(self.estimates) >= 8:
            values = torch.stack(self.estimates)
            target = values.mean(0)
            radius = 2 * values.var(0, unbiased=True).sum().sqrt() / len(values)**.5
            self.attempts += 1
            if radius <= .05 * target.norm().clamp_min(.01):
                self.basis.append(self.axis)
                self.targets.append(target)
                self.radii.append(radius)
                self.admitted += 1
            self.axis = None
            self.estimates.clear()

    @torch.no_grad()
    def protect(self):
        if self.basis:
            q = torch.stack(self.basis,1)
            residual = self.weight @ q - torch.stack(self.targets,1)
            scale = (1 - torch.stack(self.radii)/residual.norm(dim=0).clamp_min(1e-8)).clamp_min(0)
            self.weight.add_((residual*scale) @ q.T, alpha=-.02)

    def tensors(self):
        return self.basis+self.targets+self.radii+self.estimates+([self.axis] if self.axis is not None else [])


class FunctionalMemory:
    def __init__(self, model):
        projection_layers = [stage[0].downsample[0] for stage in
                             (model.backbone.layer2,model.backbone.layer3,model.backbone.layer4)]
        head = next(m for m in model.head.modules() if isinstance(m, nn.Linear))
        self.banks = [ResponseBank(m) for m in projection_layers + [head]]
        self.step = 0

    def begin(self):
        self.step += 1
        for bank in self.banks:
            bank.observe = self.step % 8 == 0 and len(bank.basis) < 4

    def end_forward(self):
        # Main CE forward installs gradient hooks. DER replay forwards collect none.
        for bank in self.banks:
            bank.observe = False

    def project(self):
        for bank in self.banks:
            bank.protect()
