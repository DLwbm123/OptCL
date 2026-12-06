"""Evaluate the fixed v0.4 protocol. Run from this directory with NumPy and SciPy."""
import csv
import math
from pathlib import Path

import numpy as np
from scipy.stats import t

ARMS = ('protect', 'old_rms', 'direction', 'batch')
D, B, N = 64, 32, 256
BETA, ETA, RHO, BUDGET = .9, .04, .96, .125
EVENT, WINDOW = 64, 32
CRITICAL_BATCH = t.ppf(.05 / WINDOW, B - 1)
CRITICAL_DIRECTION = t.ppf(.05 / WINDOW, D - 1)


def dot(left, right):
    return np.einsum('...i,...i->...', left, right)


def project(candidate, center, radius):
    offset = candidate - center
    length = np.sqrt(dot(offset, offset))
    return center + np.minimum(1., radius / np.maximum(length, 1e-100))[..., None] * offset


def simulate(geometry, case, seeds, three_batch=None):
    # Axes are stream, policy, parameter. Samples are shared across policies.
    arms = ARMS if three_batch is None else ('protect', 'old_rms', 'batch_three', 'batch')
    group = len(seeds)
    rngs = [np.random.default_rng([int(seed), geometry, case]) for seed in seeds]
    theta = np.zeros((group, len(arms), D))
    m, anchor = np.zeros_like(theta), theta.copy()
    constant, cross, variance, evidence = np.zeros((4, group, len(ARMS)))
    omega = 0.
    metrics = {name: np.zeros_like(cross) for name in (
        'loss_sum', 'early_alert', 'alerts', 'better', 'worse', 'missed',
        'selected_gain', 'false_direction_event', 'end_old_loss')}
    for n in range(EVENT + WINDOW):
        post = n >= EVENT
        target = 4. if post and case in (2, 3) else -4.
        std = 4. if post and case in (1, 3) else 1.
        width = D if geometry == 0 else 1
        noise = np.stack([rng.normal(size=(B, width)) for rng in rngs])
        noise *= std * math.sqrt(B / width)
        distance = theta.copy()
        distance[..., 0] -= target
        mu = .25 * distance
        g = mu.copy()
        mean_noise = noise.mean(axis=1)
        g[..., :width] += mean_noise[:, None, :]
        mnorm = np.sqrt(dot(m, m))
        unit = m / np.maximum(mnorm[..., None], 1e-100)
        x = dot(g, unit)
        g2 = dot(g, g)
        spread = np.sqrt(np.maximum(g2 - x*x, 0.) / (D-1))
        batch_noise = np.einsum('sbi,sai->sab', noise, unit[..., :width])
        se = batch_noise.std(axis=-1, ddof=1) / math.sqrt(B)
        alerts = np.zeros_like(x, dtype=bool)
        if n:
            ell = dot(g, m) / (1 - BETA**n)
            if n == 1:
                cross = ell.copy()
            else:
                delta = cross - ell
                z = np.clip(delta / np.sqrt(variance + 1e-24), -2., 2.)
                if n >= 51:
                    evidence = np.maximum(0., .5 * evidence + z - .25)
                    alerts[:, 1] = evidence[:, 1] > 2.5
                    evidence[alerts] = 0.
                    alerts[:, 2] = x[:, 2] < CRITICAL_DIRECTION * spread[:, 2]
                    alerts[:, 3] = x[:, 3] < CRITICAL_BATCH * se[:, 3]
                    alerts &= mnorm > 0
                variance = BETA * variance + (1 - BETA) * delta**2
                cross += (1 - BETA**2) / (1 - BETA**(n+1)) * (ell-cross)
        next_m = BETA * m + (1 - BETA) * g
        if three_batch is not None:
            # Column two contains the three-batch policy in the follow-up.
            alerts[:, 2] = three_batch(n, x[:, 2], se[:, 2], mnorm[:, 2],
                                        dot(m[:, 2], next_m[:, 2]))
        m = next_m
        offset = theta - anchor
        s2 = ETA**2 * g2
        A = 1 + s2 * omega / (2 * BUDGET)
        center = -(s2 * omega / (2 * BUDGET * A))[..., None] * offset
        slack = 1 - (constant + .5 * omega * dot(offset, offset)) / BUDGET
        assert np.min(slack) >= -1e-10
        radius = np.sqrt(np.maximum(0, dot(center, center) + s2 * slack / A))
        keep = project(-ETA * m / (1 - BETA**(n+1)), center, radius)
        fresh = project(-ETA * g / A[..., None], center, radius)
        step = np.where(alerts[..., None], fresh, keep)
        used = dot(step, step) / np.maximum(s2, 1e-100)
        used += (constant + .5 * omega * dot(offset + step, offset + step)) / BUDGET
        assert np.isfinite(used).all() and used.max() <= 1 + 1e-9
        if post:
            keep_loss = .125 * dot(distance + keep, distance + keep)
            fresh_loss = .125 * dot(distance + fresh, distance + fresh)
            gain = keep_loss - fresh_loss
            metrics['loss_sum'] += np.where(alerts, fresh_loss, keep_loss)
            metrics['alerts'] += alerts
            metrics['early_alert'] = np.maximum(metrics['early_alert'], alerts & (n < EVENT+6))
            metrics['better'] += alerts & (gain > 1e-12)
            metrics['worse'] += alerts & (gain < -1e-12)
            metrics['missed'] += ~alerts & (gain > 1e-12)
            metrics['selected_gain'] += alerts * gain
            metrics['false_direction_event'] = np.maximum(metrics['false_direction_event'],
                                                         alerts & (dot(mu, unit) >= 0))
        theta += step
        gap = theta - anchor
        u, v = RHO * omega, 1 - RHO
        omega = u + v
        constant = RHO * constant + u*v/(2*omega) * dot(gap, gap)
        anchor += v/omega * gap
    old = theta.copy()
    old[..., 0] += 4
    metrics['end_old_loss'] = .125 * dot(old, old)
    for i, seed in enumerate(seeds):
        for j, arm in enumerate(arms):
            yield dict(geometry=('iso','rank1')[geometry],
                       case=('static','variance','reverse','joint')[case],
                       seed=seed, arm=arm, **{k: v[i,j] for k,v in metrics.items()})


if __name__ == '__main__':
    path = Path('streams.csv')
    with path.open('x', newline='') as handle:
        writer = None
        for geometry in range(2):
            for case in range(4):
                for start in range(61000, 61000+N, 32):
                    for row in simulate(geometry, case, range(start, start+32)):
                        if writer is None:
                            writer = csv.DictWriter(handle, fieldnames=row)
                            writer.writeheader()
                        writer.writerow(row)
                print('Completed condition', geometry, case, flush=True)
