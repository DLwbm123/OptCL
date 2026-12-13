"""Chord coordinates on disjoint row or column rotations. No model-sized Jacobian."""
import math
from collections import defaultdict

import numpy as np
import torch


class Axes:
    def __init__(self, params, proposal, right):
        self.parts = []
        self.shapes = [(len(p), p.numel()//len(p)) for p in params]
        self.right = right
        self.sizes = [p.numel() for p in params]
        self.lengths = []
        self.names = []
        for i, u in enumerate(self.pairs(proposal)):
            self.parts.append(u.double())
            self.lengths.append(len(u))
            self.names.extend([i] * len(u))
        self.scale = torch.cat([p.norm(dim=(1, 2)) for p in self.parts])
        assert self.scale.numel() > 0

    def pairs(self, flat):
        for q, shape in zip(flat.split(self.sizes), self.shapes):
            z = q.reshape(shape)
            if self.right:
                z = z.T
            n, d = z.shape
            yield z[:n//2*2].reshape(n//2, 2, d)

    def components(self, flat):
        even, odd = [], []
        for p, h in zip(self.parts, self.pairs(flat)):
            grad = h.double()
            even.append((grad*p).sum((1, 2)))
            odd.append((grad[:, 1]*p[:, 0] - grad[:, 0]*p[:, 1]).sum(1))
        return torch.cat(even), torch.cat(odd)

    def coordinates(self, change, angle):
        # Exactly copy the active set and angle signs of v144, including ties.
        _, orient = self.components(change)
        sign = orient.sign()
        return (2*math.sin(math.radians(angle)/2)) * self.scale * sign

    def tangent(self, weight, x=None):
        """Adjoint of the derivative of QJ-J with respect to each chord."""
        even, odd = self.components(weight)
        scale = self.scale.masked_fill(self.scale == 0, 1.)
        if x is None:
            return odd/scale
        t = x/scale
        return ((1 - .5*t.square())*odd/(1 - .25*t.square()).sqrt() - t*even)/scale

    def change(self, x):
        scale = self.scale.masked_fill(self.scale == 0, 1.)
        t = x/scale
        assert torch.isfinite(t).all() and t.abs().max() < 2
        pieces = []
        for q, shape, u in zip(self.parts, self.shapes, t.split(self.lengths)):
            z = x.new_zeros(shape)
            if self.right:
                z = z.T
            k = u[:, None]
            cosm1 = -.5*k.square()
            sine = k*(1-.25*k.square()).sqrt()
            z[:2*len(q):2] = cosm1*q[:, 0] - sine*q[:, 1]
            z[1:2*len(q):2] = cosm1*q[:, 1] + sine*q[:, 0]
            pieces.append((z.T if self.right else z).reshape(-1))
        return torch.cat(pieces)


def redistribute(axes, pilot, a, b, derivative, cfg, rng):
    """Compute directed and matched random arcs in small independent blocks."""
    width = cfg["block"]
    assert 4 <= width <= 32
    phase = math.radians(cfg["phase_deg"])
    arr = torch.stack([pilot, a, b, derivative, axes.scale]).detach().cpu().numpy()
    assert np.isfinite(arr).all()
    by = defaultdict(list)
    for i, (matrix, s) in enumerate(zip(axes.names, arr[4])):
        if s:
            by[matrix, math.frexp(s)[1]].append(i)
    # A padded coordinate gets zero mass even in the random proposal.
    batches = [g[j:j+width] for g in by.values() for j in range(0, len(g), width)]
    idx = np.full((len(batches), width), -1, dtype=np.int64)
    for i, block in enumerate(batches):
        idx[i, :len(block)] = block
    mask = idx >= 0
    x, u, v, h, scale = arr[:, idx]*mask
    def norm(z):
        return np.linalg.norm(z, axis=1, keepdims=True)
    def inner(y, z):
        return (y*z).sum(1, keepdims=True)
    def unit(z):
        return z/np.maximum(norm(z), 1.e-100)
    # Thin SVD has only two columns, independently per block of <= 32 planes.
    basis, s, _ = np.linalg.svd(np.stack([unit(u), unit(v)], -1), full_matrices=False)
    basis *= (s > 1.e-12)[:, None, :]
    basis *= mask[:, :, None]
    def project(g):
        return np.einsum("bnd,bd->bn", basis, np.einsum("bnd,bn->bd", basis, g))
    center = project(x)
    free = x - center
    radius = norm(free)
    normal = unit(free)
    def residual(g):
        z = g - project(g)
        return z - inner(normal, z)*normal
    t = residual(h)
    r = rng.standard_normal(h.shape)*mask
    w = residual(r)
    move = ((radius > 1.e-9*norm(x)) & (norm(t) > 1.e-9*norm(h)) &
            (norm(w) > 1.e-9*norm(r)) & (mask.sum(1, keepdims=True) >= 4))
    def arc(z):
        trial = center + math.cos(phase)*free - math.sin(phase)*radius*unit(z)
        y = np.where(move, trial, x)
        assert np.all(np.abs(y[mask]) < 2*scale[mask])
        answer = np.zeros_like(arr[0])
        answer[idx[mask]] = y[mask]
        return torch.as_tensor(answer, device=pilot.device)
    out = [arc(t), arc(w)]
    stats = dict(blocks=len(batches), moved_blocks=int(move.sum()), planes=len(axes.names),
                 affected=int((mask*move).sum()), arc_derivative=-float((move*radius*norm(t)).sum()))
    return out[0], out[1], stats


def compare(x, y, a, b):
    def ratio(u, den):
        return float(u.abs()/den.clamp_min(1.e-40))
    return dict(distance_error=ratio(y.norm()-x.norm(), x.norm()),
                old_error=ratio(a@(y-x), a.norm()*x.norm()),
                new_error=ratio(b@(y-x), b.norm()*x.norm()),
                relative_move=ratio((y-x).norm(), x.norm()))
