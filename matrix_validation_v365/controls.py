"""One delayed old-response ablation. Use only for the matched comparison."""
import torch
from matrix_probe_v364.optimizer import WindowStep
from matrix_window_v363.optimizer import merge, build


class ResetStep(WindowStep):
    """Use the delayed snapshot on both factor blocks, preserving the basis."""

    @torch.no_grad()
    def step(self, closure=None):
        tick = self.param_groups[0]["tick"] + 1
        refresh = tick >= 40 and tick % 20 == 0
        saved = []
        if refresh and tick > 40:
            for ps, _ in self.layout:
                s = self.state[ps[0]]
                saved.append((s["basis"], s["entry"], s["energy"], *s["pending"]))
        super().step(closure)
        if not refresh:
            return
        errors = []
        for j, (ps, _) in enumerate(self.layout):
            s = self.state[ps[0]]
            if saved:
                q, entry, e, z, y = saved[j]
                # Recompute just the joint merge with W_(tick-20) Q in
                # place of the inherited response. Step tick already ran.
                u, target, energy = merge(q, entry, e.double(), z, y, torch.ones(
                    z.size(0), z.size(-1), dtype=torch.double, device=z.device))
                errors.extend([(u.float()-s["basis"]).abs().max(),
                               (energy.float()-s["energy"]).abs().max()])
                s["target"] = target.float()
            w = torch.stack([p.flatten(1) for p in ps])
            s["entry"] = w @ s["basis"]
        if errors:
            assert torch.stack(errors).max().item() < 1e-6


def make(parameters, rule, plan):
    if rule == "adam":
        return torch.optim.Adam(parameters, lr=plan["lr_adam"])
    if rule in ("carry01", "fresh1"):
        return build(parameters, rule)
    if rule == "reset":
        return ResetStep(parameters, lr=plan["lr_matrix"])
    strength = {"none":0., "weak":.3, "window":1.}[rule]
    return WindowStep(parameters, strength=strength, lr=plan["lr_matrix"])
