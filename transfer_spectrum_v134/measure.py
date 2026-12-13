"""Read only the matrices updated by all optimizers. No training control here."""
import math
import numpy as np
import torch


def flat(p):
    return p.detach().reshape(p.size(0), -1)


def snapshot(ps):
    return [flat(p).clone() for p in ps]


def gram(x):
    a = x if x.size(0) <= x.size(1) else x.T
    return a @ a.T


def singular(x):
    # Sum in FP64 on CPU after an FP32 contraction with TF32 disabled.
    val = np.linalg.eigvalsh(gram(x).cpu().double().numpy())
    return np.sqrt(val[::-1].clip(min=0))


def product_singular(block, before):
    # Difference of LoRA products, via two reduced QR factorizations.
    a, b = before
    left = torch.cat([block.b.detach(), -b], dim=1)
    right = torch.cat([block.a.detach(), a], dim=0).T
    r = np.linalg.qr(left.cpu().double().numpy(), mode='r')
    s = np.linalg.qr(right.cpu().double().numpy(), mode='r')
    return block.scale * np.linalg.svd(r @ s.T, compute_uv=False)


def stats(s):
    energy = s*s
    mass = float(energy.sum())
    assert mass > 0 and np.isfinite(s).all()
    indices = [0, (len(s)-1)//4, (len(s)-1)//2, 3*(len(s)-1)//4, len(s)-1]
    return dict(op=float(s[0]), fro=math.sqrt(mass), concentration=float(energy[0]/mass),
                stable=float(mass/energy[0]), top5=float(energy[:5].sum()/mass),
                spectrum=[float(s[i]) for i in indices])


def cosine(x, y):
    a = x.reshape(-1)
    b = y.reshape(-1)
    return float(a.dot(b)/(a.norm()*b.norm()).clamp_min(1e-30))


@torch.no_grad()
def measure(ps, start, prev, older, blocks):
    layers = []
    for p, a, b, c in zip(ps, start, prev, older):
        dx = flat(p) - b
        total = flat(p) - a
        layers.append(dict(step=stats(singular(dx)), cumulative=stats(singular(total)),
                           coherence=cosine(dx, b-a), consecutive=cosine(dx, b-c)))
    effective = []
    if blocks:
        for i, module in enumerate(blocks):
            sel = slice(2*i,2*i+2)
            effective.append(dict(step=stats(product_singular(module, prev[sel])),
                                  cumulative=stats(product_singular(module, start[sel]))))
    return layers, effective


def variants(x, alpha):
    # Preserve singular vectors. Both polynomials are increasing on [0, sigma_max].
    h = gram(x)
    top2 = float(np.linalg.eigvalsh(h.cpu().double().numpy())[-1])
    assert top2 > 0
    delta = (h @ x if x.size(0) <= x.size(1) else x @ h) * (alpha / top2)
    soften, sharpen = x - delta, x + delta
    adjust = x.norm()/soften.norm()
    return dict(soft=soften*adjust, sharp=sharpen*(x.norm()/sharpen.norm()),
                scale=x*((1-alpha)*adjust))


@torch.no_grad()
def interventions(ps, start, blocks, alpha, evaluate):
    saved = snapshot(ps)
    deltas = [variants(x-a, alpha) for x, a in zip(saved, start)]
    records = {}
    try:
        for name in ('soft', 'sharp', 'scale'):
            spec = []
            for p, a, options in zip(ps, start, deltas):
                p.copy_((a+options[name]).view_as(p))
                spec.append(stats(singular(flat(p)-a)))
            products = [stats(product_singular(b, start[2*i:2*i+2]))
                        for i, b in enumerate(blocks)]
            records[name] = dict(scores=evaluate(), spec=spec, effective=products)
    finally:
        for p, x in zip(ps, saved):
            p.copy_(x.view_as(p))
    assert all(torch.equal(flat(p), x) for p,x in zip(ps,saved))
    return records
