"""A fixed-cost spectral redistribution inside the native matrix step."""
import torch
from matrix import tr, dot, norm


def spread(g, b, rho):
    gram = b @ tr(b)
    normalized = gram / norm(gram).clamp_min(1e-28)
    c = b - rho * (normalized @ b)
    gb, gc = dot(g, b), dot(g, c)
    ok = (gb < -1e-24) & (gc < -1e-24) & (gc <= (1-abs(rho)-1e-5)*gb)
    s = torch.where(ok, c * (gb / gc.clamp_max(-1e-24)), b)
    return s, ok


class Rule:
    def __init__(self, name, cfg):
        self.name = name
        self.rho = cfg["rho"]

    def __call__(self, i, g, b, h, weights, memory):
        on = self.name != "joint"
        if self.name in ("fresh", "shared"):
            on = (memory is None) == (self.name == "fresh")
        if on:
            s, ok = spread(g, b, -self.rho if self.name == "sharpen" else self.rho)
            if self.name == "stretch":
                s = b * (norm(s) / norm(b).clamp_min(1e-25))
        else:
            s, ok = b, torch.zeros_like(norm(g), dtype=torch.bool)
        return s, h, ok

    def update(self, i, delta, memory):
        pass
