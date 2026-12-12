"""Full-panel block allocation without storing prefix activations."""
from copy import deepcopy
import torch

from .blocks import BlockStep, group
from .step import factor


class RecomputeStep(BlockStep):
    @torch.no_grad()
    def __init__(self, model, panel, loader, risk=True):
        self.model = model
        self.fixed = None
        self.risk = risk
        self.loader = loader
        # Exactly one entry-parameter copy. The same tensors serve as
        # interpolation anchors and as the prefix used for hybrid inference.
        self.origin = deepcopy(model).eval().requires_grad_(False)
        self.origin.fc = torch.nn.Identity()
        weights = dict(self.origin.named_parameters())
        self.anchor = [(p,weights[n],group(n)) for n,p in model.named_parameters()
                       if not n.startswith("fc.")]
        x, _ = panel()
        self.x = x.bfloat16()
        if not torch.equal(self.x.float(),x):
            raise ValueError("Entry features would lose precision in BF16")
        self.mean, _, self.reg, g = factor(x.double())
        self.factor = torch.linalg.cholesky(g)

    @property
    def design(self):
        return self.x.double()-self.mean

    @torch.no_grad()
    def proposal(self, candidate):
        entry = self.origin
        model = self.model
        a,b = [],[]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for x,_ in self.loader():
                stem = entry.maxpool(entry.relu(entry.bn1(entry.conv1(x))))
                x2 = entry.layer2(entry.layer1(stem))
                x3 = entry.layer3(x2)
                a.append(model.avgpool(model.layer4(x3)).flatten(1).float())
                b.append(model.avgpool(model.layer4(model.layer3(x2))).flatten(1).float())
        return [self.x.float(),torch.cat(a),torch.cat(b),candidate]
