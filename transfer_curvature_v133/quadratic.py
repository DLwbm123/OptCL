"""Closed-form controls. Labels are evaluated only after the predictions."""
import torch
from risk import controls, fit, prepare, predict


def simulate(cfg):
    gen = torch.Generator().manual_seed(cfg["synthetic_seed"])
    def noise(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.float64)

    records = []
    for j in range(cfg["world_count"]):
        a, b = noise(40, 2), noise(2, 32)
        bank, extra = noise(40, 32), noise(16, 32)
        d = noise(32)
        d = d / d.norm()
        probes = noise(6, 32)
        probes = probes / probes.norm(dim=1, keepdim=True)
        for world in cfg["worlds"]:
            rows = a @ b
            if world != "rank2":
                rows = rows + .5 * bank
            states = fit(rows, cfg["rank"])
            updated = prepare(states, d)
            base = controls(rows, cfg["rank"], d)
            # F(t) = mean_i (1+r_i^T t)^2/2 + unseen quadratic penalty.
            h = rows.T @ rows / len(rows)
            if world == "shift":
                h += extra.T @ extra / len(extra)
            g = rows.mean(0)
            def value(t):
                return g.dot(t) + .5 * t.dot(h @ t) + .5
            for k, p in enumerate(probes):
                for sign in (-1, 1):
                    v = p * sign * .1
                    y = predict(base, states, updated, v)
                    y["local"] = (g + h @ d).dot(v)
                    true = float(value(d + v) - value(d))
                    if world == "rank2":
                        assert abs(float(y["dynamic"]) - true) < 1e-10
                    if world != "shift":
                        assert abs(float(y["full"]) - true) < 1e-10
                    records.append(dict(world=world, seed_index=j, probe=k, sign=sign,
                                        truth=true, **{m:float(t) for m,t in y.items()}))
    return records
