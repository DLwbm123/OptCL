"""Train-only moments and a common-row correction for a growing linear head."""
from dataclasses import dataclass

import torch


@dataclass
class Moments:
    mean: torch.Tensor
    second: torch.Tensor
    scale: torch.Tensor

    @classmethod
    def measure(cls, features, logits):
        x = features.double()
        return cls(x.mean(0), x.T @ x / len(x), logits.double().std(1, correction=0).mean())


def fit(old, new):
    """Equal group mass, ridge on slope only. Midpoint is the unpenalized intercept."""
    center = (old.mean + new.mean) / 2
    delta = (new.mean - old.mean) / 2
    covariance = (old.second + new.second) / 2 - torch.outer(center, center)
    ridge = (covariance.trace() - delta.square().sum()) / len(delta)
    system = covariance + ridge * torch.eye(len(delta), device=delta.device, dtype=delta.dtype)
    slope = torch.linalg.solve(system, delta)
    residual = (system @ slope - delta).norm() / delta.norm().clamp_min(1e-12)
    if not (ridge > 0 and residual < 1e-8):
        raise ArithmeticError("invalid regression")
    return slope.float(), -(center @ slope).float()


def match_means(head):
    weights, biases = head.weight.float(), head.bias.float()
    return (weights[:-10].mean(0) - weights[-10:].mean(0),
            biases[:-10].mean() - biases[-10:].mean())
