"""Model-independent finite-step predictions from rows of training gradients."""
import torch
from math import sqrt


def decompose(rows, rank):
    n = len(rows)
    # Sample-space Gram matrix, no parameter-by-parameter dense matrix.
    gram = rows @ rows.T
    eig, basis = torch.linalg.eigh(gram.double().cpu())
    assert eig[-1] > 0 and eig[0] >= -1e-5 * eig[-1]
    factor = (basis[:, -rank:].T.to(rows).contiguous() @ rows) / sqrt(n)
    diag = rows.square().mean(0)
    tail = diag - factor.square().sum(0)
    assert float(tail.clamp_max(0).sum().abs()) <= 1e-4 * float(diag.sum())
    return rows.mean(0), factor, tail.clamp_min(0)


def multiply(state, vec):
    _, u, residual = state
    return u.T @ (u @ vec) + residual * vec


def fit(rows, rank):
    assert len(rows) % 2 == rank % 2 == 0 and rank <= len(rows)
    return tuple(decompose(block, rank // 2) for block in rows.chunk(2))


def prepare(states, displacement):
    return tuple((s[0] + multiply(s, displacement), s[1], s[2]) for s in states)


def increment(state, step):
    return state[0].dot(step) + .5 * step.dot(multiply(state, step))


def risk(states, step):
    first, second = (increment(s, step) for s in states)
    return (first + second) / 2, torch.maximum(first, second)


def controls(rows, rank, d):
    g, u, _ = decompose(rows, rank)
    diag = rows.square().mean(0)
    return g, diag, u, rows, d


def predict(base, states, transported, step):
    # full uses the uncompressed observed gradient bank for reference only.
    g, diag, u, rows, d = base
    linear = g.dot(step)
    z = d + .5 * step
    dynamic, guard = risk(transported, step)
    return dict(fixed=linear, diagonal=linear + (diag * z).dot(step),
                lowrank=linear + (u @ z).dot(u @ step),
                static=risk(states, step)[0], dynamic=dynamic, guard=guard,
                full=linear + (rows @ z).dot(rows @ step) / len(rows))


def nbytes(states):
    return sum(x.numel() * x.element_size() for state in states for x in state)
