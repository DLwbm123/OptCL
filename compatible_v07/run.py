"""Shared-state intervention study on compatible, randomly oriented regressions."""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'quadratic_v05'))
from run import ThreeBatch, base

ARMS = ('momentum_half', 'momentum', 'momentum_double', 'adam', 'protect',
        'three_full', 'three_half', 'oracle_null')
LR = .04 * np.array([.5, 1., 2., 1., 1., 1., 1., 1.])[:, None]
LEVELS = np.array([.25, .10, .025])
WARM, NEW, RETURN = 192, 96, 32


def simulate(seed):
    rng = np.random.default_rng(seed)
    u, v = np.linalg.qr(rng.normal(size=(base.D, 2)))[0].T
    arms = len(ARMS)
    theta = np.zeros((arms, base.D))
    m, second, anchor = np.zeros_like(theta), np.zeros_like(theta), theta.copy()
    c = np.zeros(arms)
    omega = 0.
    gate = ThreeBatch(arms)
    matched = np.full((len(LEVELS), arms), np.nan)
    best = np.full(arms, np.inf)
    admissible = np.ones(arms, dtype=bool)
    revisit = np.full(arms, RETURN+1)
    alerts = np.zeros(arms, int)
    for n in range(WARM + NEW + RETURN):
        new = WARM <= n < WARM + NEW
        axis, goal = (u+v, 2.) if new else (u, 1.)
        old_at_start = theta @ u - 1
        residual = theta @ axis - goal
        if n == WARM:
            assert np.allclose(theta, theta[0]) and np.allclose(m, m[0])
            assert np.allclose(anchor, anchor[0]) and np.allclose(c, c[0])
            assert np.allclose(gate.history, gate.history[:, :1], equal_nan=True)
            switch_loss = .5 * old_at_start**2
            admissible &= switch_loss <= .02
            best[admissible] = .5 * residual[admissible]**2
        z, eps = rng.normal(size=(2, base.B))
        slopes = (residual[:, None]*z - .05*eps)*z
        g = slopes.mean(axis=1)[:, None] * axis
        norm = np.linalg.norm(m, axis=1)
        projected = slopes * ((m @ axis)/np.maximum(norm, 1e-100))[:, None]
        next_m = base.BETA*m + (1-base.BETA)*g
        alarm = gate(n, projected.mean(axis=1), projected.std(axis=1, ddof=1)/np.sqrt(base.B),
                     norm, base.dot(m, next_m))
        m = next_m
        second = .999*second + .001*g*g
        mhat = m/(1-base.BETA**(n+1))
        offset = theta-anchor
        s2 = base.ETA**2 * base.dot(g,g)
        A = 1+s2*omega/(2*base.BUDGET)
        center = -(s2*omega/(2*base.BUDGET*A))[:, None]*offset
        slack = 1 - (c+.5*omega*base.dot(offset,offset))/base.BUDGET
        protected = slice(4,7)
        assert np.min(slack[protected]) >= -1e-9
        radius = np.sqrt(np.maximum(0,base.dot(center,center)+s2*slack/A))
        keep = base.project(-base.ETA*mhat,center,radius)
        fresh = base.project(-base.ETA*g/A[:,None],center,radius)
        step = keep.copy()
        if n >= WARM:
            step[:3] = -LR[:3]*mhat[:3]
            step[3] = -LR[3]*mhat[3]/(np.sqrt(second[3]/(1-.999**(n+1)))+1e-8)
            for j, strength in ((5,1.),(6,.5)):
                if alarm[j]:
                    step[j] += strength*(fresh[j]-keep[j])
                    alerts[j] += int(new)
            step[7] = -LR[7]*mhat[7]
            if new:
                step[7] -= (step[7] @ u)*u
        use = base.dot(step,step)/np.maximum(s2,1e-100)
        use += (c+.5*omega*base.dot(offset+step,offset+step))/base.BUDGET
        assert np.all(use[protected] <= 1+1e-8)
        theta += step
        old_after = theta @ u - 1.
        if new:
            after = theta @ axis - goal
            for j, level in enumerate(LEVELS):
                # First segment entry into the target residual interval, including overshoots.
                boundary = np.sign(residual)*np.sqrt(2*level)
                crossed = (residual-boundary)*(after-boundary) <= 0
                select = np.isnan(matched[j]) & crossed & (.5*residual**2 >= level) & (after != residual)
                f = (boundary[select]-residual[select])/(after[select]-residual[select])
                matched[j,select] = .5*(old_at_start[select]+f*(old_after[select]-old_at_start[select]))**2
            admissible &= .5*old_after**2 <= .02
            best[admissible] = np.minimum(best[admissible], .5*after[admissible]**2)
            if n == WARM+NEW-1:
                revisit[.5*old_after**2 <= .005] = 0
        if n >= WARM+NEW:
            revisit[(revisit == RETURN+1) & (.5*old_after**2 <= .005)] = n-WARM-NEW+1
        gap = theta-anchor
        weight = base.RHO*omega
        omega = weight+1-base.RHO
        c = base.RHO*c + weight*(1-base.RHO)/(2*omega)*base.dot(gap,gap)
        anchor += (1-base.RHO)/omega*gap
    assert abs((u+v) @ u - 1) < 1e-12
    for i, arm in enumerate(ARMS):
        yield dict(seed=seed, arm=arm, switch_old=switch_loss[i], old025=matched[0,i],
                   old010=matched[1,i], old0025=matched[2,i], budget_new=best[i],
                   revisit=revisit[i], alerts=alerts[i])


if __name__ == '__main__':
    with Path('streams.csv').open('x', newline='') as out:
        writer = None
        for seed in range(67000,67256):
            for row in simulate(seed):
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
