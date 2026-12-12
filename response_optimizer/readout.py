"""Separate analytic readout. The optimizer does not need this for updates."""
import torch
from torch import nn
from torch.nn import functional as F


class JointReadout(nn.Module):
    """Cumulative ridge regression with an unpenalized intercept.

    observe() consumes training features once at the end of a task.
    Its rows use global arrival-order labels. The head in the network stays untouched.
    """
    def __init__(self, dim, classes, device, normalize=True):
        super().__init__()
        self.normalize = normalize
        for name, shape in (("gram", (dim, dim)), ("rhs", (dim, classes)),
                            ("counts", (classes,))):
            self.register_buffer(name, torch.zeros(*shape, dtype=torch.float64, device=device))
        self.register_buffer("active", torch.zeros((), dtype=torch.long, device=device))
        self.register_buffer("coef", None, persistent=False)
        self.register_buffer("intercept", None, persistent=False)

    def features(self, f):
        return F.normalize(f.double(), dim=1) if self.normalize else f.double()

    @torch.no_grad()
    def observe(self, x, labels, known):
        assert x.shape[1] == self.rhs.shape[0] and 0 < known <= self.rhs.shape[1]
        assert len(x) == len(labels) and (labels < known).all() and (labels >= self.active).all()
        h = self.features(x)
        onehot = F.one_hot(labels, self.rhs.shape[1]).double()
        self.gram.add_(h.T @ h)
        self.rhs.add_(h.T @ onehot)
        self.counts.add_(onehot.sum(0))
        self.active.fill_(known)
        self.fit()

    @torch.no_grad()
    def fit(self):
        k = int(self.active)
        counts = self.counts[:k]
        if k < 1 or not (counts > 0).all():
            raise ValueError("Missing seen class")
        n = counts.sum()
        mu = self.rhs.sum(1)/n
        cov = self.gram-n*torch.outer(mu, mu)
        cov.diagonal().add_((cov.trace()/len(mu)).clamp_min(1e-14))
        self.coef = torch.linalg.solve(cov, self.rhs[:, :k]-torch.outer(mu, counts))
        self.intercept = counts/n - mu @ self.coef

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self.coef = self.intercept = None

    @torch.no_grad()
    def forward(self, x):
        if self.coef is None:
            self.fit()
        return self.features(x) @ self.coef + self.intercept
