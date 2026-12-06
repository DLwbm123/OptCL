"""Matched and fully online direction-estimation probes with paired innovations."""
import csv
from pathlib import Path
import numpy as np

ARMS = ('momentum', 'adam', 'selective', 'rotating', 'oracle')
D, B, WARM, NEW, RETURN = 64, 32, 192, 96, 32


def normalized(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-30)


def simulate(seed, scenario, fork):
    rng = np.random.default_rng(seed)
    u,w,v = np.linalg.qr(rng.normal(size=(D,3)))[0].T
    rank_two = scenario != 'rank1'
    interference = w if scenario == 'rank2_off' else u
    new_axis = interference + v
    target = 1. if scenario == 'rank2_off' else 2.
    count = len(ARMS)
    theta = np.zeros((count,D))
    m = np.zeros_like(theta)
    second = np.zeros(D)
    q = np.zeros((2,D))
    matched = np.full(count,np.nan)
    hit = np.full(count,NEW+1)
    revisit = np.full(count,RETURN+1)
    intervened = np.zeros(2,dtype=int)

    def old_loss(t):
        return .5*((t@u-1)**2 + rank_two*(t@w)**2)

    for n in range(WARM+NEW+RETURN):
        new = WARM <= n < WARM+NEW
        z1,z2,e = rng.normal(size=(3,B))
        residual = theta@new_axis-target
        if n == WARM:
            switch = old_loss(theta)
            align = (q@interference)**2
            if fork:
                np.testing.assert_allclose(theta, np.broadcast_to(theta[0],theta.shape), atol=1e-12)
            already = .5*residual**2 <= .1
            matched[already] = switch[already]
            hit[already] = 0
        if new:
            err = residual[:,None]*z1-.05*e
            g = (err*z1).mean(axis=1)[:,None]*new_axis
        else:
            err = (theta@u-1)[:,None]*z1 + rank_two*(theta@w)[:,None]*z2-.05*e
            g = (err*z1).mean(axis=1)[:,None]*u + rank_two*(err*z2).mean(axis=1)[:,None]*w
        m = .9*m + .1*g
        second = .999*second + .001*g[1]**2
        step = -.04*m/(1-.9**(n+1))
        h = normalized(g[2:4])
        same = (q*h).sum(axis=1)
        valid = np.linalg.norm(q,axis=1) > .5
        mixed = valid & (same**2 < .9)
        if not fork or n >= WARM:
            step[1] /= np.sqrt(second/(1-.999**(n+1)))+1e-8
            step[2:4] -= (mixed*(q*step[2:4]).sum(axis=1))[:,None]*q
            if new:
                intervened += mixed
        update = np.array([same[0]**2 >= .9, True])
        proposed = normalized(q+.05*same[:,None]*(h-same[:,None]*q))
        q = np.where(valid[:,None], np.where(update[:,None], proposed, q), h)
        if new:
            step[4] -= (step[4]@u)*u
            if rank_two:
                step[4] -= (step[4]@w)*w
            after = residual+step@new_axis
            bound = np.sign(residual)*np.sqrt(.2)
            crossed = np.isnan(matched) & ((residual-bound)*(after-bound)<=0) & (after!=residual)
            weight = (bound[crossed]-residual[crossed])/(after[crossed]-residual[crossed])
            matched[crossed] = old_loss(theta[crossed]+weight[:,None]*step[crossed])
            hit[crossed] = n-WARM+1
        theta += step
        if n >= WARM+NEW-1:
            revisit[(revisit==RETURN+1)&(old_loss(theta)<=.005)] = n-(WARM+NEW-1)
    for i,arm in enumerate(ARMS):
        learned = 2 <= i <= 3
        yield [seed,scenario,'fork' if fork else 'online',arm,switch[i],matched[i],hit[i],
               revisit[i],align[i-2] if learned else '',intervened[i-2] if learned else '']


if __name__ == '__main__':
    with Path('streams.csv').open('x',newline='') as f:
        out = csv.writer(f)
        out.writerow('seed scenario track arm switch_old matched_old reach revisit alignment interventions'.split())
        for scenario in ('rank1','rank2_on','rank2_off'):
            for fork in (True,False):
                for seed in range(69000,69256):
                    out.writerows(simulate(seed,scenario,fork))
                print(scenario, fork, flush=True)
