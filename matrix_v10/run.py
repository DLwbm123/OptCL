"""Run from an empty output directory with one BLAS thread."""
import csv
import gzip
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

D, M, B, R = 64, 48, 16, 2
ARMS = ('adam', 'euclidean', 'metric', 'anchor', 'immediate', 'oracle')
CASES = ('on', 'off', 'short', 'weak')
RATES = (.01, .02)


class Optimizer:
    def __init__(self, arm, rate):
        self.arm, self.rate, self.t = arm, rate, 0
        self.m = np.zeros((M, D))
        self.v = np.zeros_like(self.m)
        self.basis = self.anchor = None
        self.previous = self.sketch = None
        self.ema = self.demand = self.energy = self.total = 0.
        self.streak = self.promoted = 0
        if arm not in ('adam', 'oracle'):
            self.sketch = np.zeros((D, R))

    def promote(self, w, basis):
        self.basis = basis.copy()
        if self.arm in ('anchor', 'immediate', 'oracle'):
            self.anchor = w @ basis
        self.promoted = self.t
        self.previous = self.sketch = None

    demand_limit = 1e-4

    def window_signal(self,w,raw):
        response = np.sum((w @ self.previous)**2)
        self.ema = .9*self.ema + .1*response
        return np.sum((raw @ self.previous)**2) / (
            self.ema + (R/D)*np.sum(w*w) + 1e-12)

    def observe(self, x, w, raw):
        self.sketch += x.T @ x[:, :R]
        if self.previous is not None:
            self.energy += np.sum((x @ self.previous)**2)
            self.total += np.sum(x*x)
            self.demand += self.window_signal(w,raw)
        if self.t % 16:
            return
        basis, s, _ = np.linalg.svd(self.sketch, full_matrices=False)
        valid = s[0] > 0 and s[-1] > 1e-8*s[0]
        if valid and self.previous is not None:
            cosine = np.linalg.svd(self.previous.T @ basis, compute_uv=False)[-1]
            stable = cosine**2 >= .99 and self.energy >= .000999*self.total
            self.streak = self.streak+1 if stable and self.demand/16 <= self.demand_limit else 0
        else:
            self.streak = 0
        if valid and (self.arm == 'immediate' or self.streak >= 2):
            self.promote(w, basis)
            return
        self.previous = basis.copy() if valid else None
        self.sketch.fill(0)
        self.energy = self.total = self.demand = 0.

    def step(self, w, x, y):
        self.t += 1
        grad = ((x @ w.T-y).T @ x)/(len(x)*M)
        self.m *= .9
        self.m += .1*grad
        self.v *= .999
        self.v += .001*grad**2
        inv = 1/(np.sqrt(self.v/(1-.999**self.t))+1e-8)
        raw = (-self.rate/(1-.9**self.t))*self.m*inv
        u = self.basis
        if u is None:
            w += raw
            if self.sketch is not None:
                self.observe(x,w,raw)
            return
        response = raw @ u
        if self.arm == 'euclidean':
            w += raw-response @ u.T
            return
        if self.anchor is not None:
            response += w @ u-self.anchor
        scaled = inv[:, :, None]*u
        gram = u.T @ scaled
        ridge = .1*np.trace(gram,axis1=1,axis2=2)/R
        for j in range(R):
            gram[:,j,j] += ridge
        coeff = np.linalg.solve(gram, response[...,None])
        w += raw-(scaled @ coeff)[...,0]

    def state_bytes(self):
        # Numeric payload only. Count optimizer scalars conservatively at eight bytes.
        arrays = sum(a.nbytes for a in vars(self).values() if isinstance(a,np.ndarray))
        return arrays+8*(2 if self.arm=='adam' else 8)


def stream(seed, case):
    rng = np.random.default_rng(seed)
    u,w,v = np.linalg.qr(rng.normal(size=(D,3)))[0].T
    a,b,c = np.linalg.qr(rng.normal(size=(M,3)))[0].T*np.sqrt(M)
    old_axes = np.stack([u,(.1 if case=='weak' else 1.)*w])
    teacher = np.stack([a,b if case=='weak' else np.zeros(M)])
    new_axis = (u if case=='on' else w)+v
    warm = 24 if case=='short' else 128
    data = []
    for t in range(warm+96+48):
        z = rng.normal(size=(B,2))
        noise = .05*rng.normal(size=(B,M))
        if warm <= t < warm+96:
            data.append((z[:,:1]*new_axis,z[:,:1]*(2*c)+noise))
        else:
            data.append((z @ old_axes,z @ teacher+noise))
    return data, warm, old_axes, teacher, new_axis, 2*c


def trial(inputs, seed, case, arm, rate, curves=None, optimizer_cls=Optimizer):
    batches,warm,axes,teacher,new,target = inputs
    old_span = np.linalg.qr(axes.T)[0]
    w = np.zeros((M,D))
    opt = optimizer_cls(arm,rate)
    old, fresh = [], []
    elapsed = [0.]
    peak = opt.state_bytes()
    for t in range(len(batches)+1):
        old.append(.5*np.sum((axes @ w.T-teacher)**2)/M)
        fresh.append(.5*np.mean((w @ new-target)**2))
        if t==warm:
            if arm=='oracle':
                opt.promote(w,old_span)
            switch_promotion = opt.promoted
            coverage = 0. if opt.basis is None else np.sum((old_span.T @ opt.basis)**2)/R
        if curves is not None:
            curves.writerow((seed,case,arm,rate,t,'%.9g'%old[-1],'%.9g'%fresh[-1],opt.promoted))
        if t==len(batches):
            break
        start = perf_counter()
        opt.step(w,*batches[t])
        duration = perf_counter()-start
        if warm <= t < warm+96:
            elapsed.append(elapsed[-1]+duration)
        peak = max(peak,opt.state_bytes())
    hit = next((h for h in range(97) if fresh[warm+h]<=.1),97)
    at = min(hit,96)
    back = next((h for h in range(49) if old[warm+96+h]<=.005),49)
    row = dict(seed=seed,case=case,arm=arm,rate=rate,old_acq=old[warm],
               hit=hit,old_target=old[warm+at],ms=elapsed[at]*1000,
               promotion_at_switch=switch_promotion,coverage_at_switch=coverage,
               final_promotion=opt.promoted,return_step=back,
               return_new=fresh[warm+96+min(back,48)],state_bytes=peak)
    for h in (2,16,32,96):
        row['old_'+str(h)]=old[warm+h]
        row['new_'+str(h)]=fresh[warm+h]
    assert np.isfinite(list(v for v in row.values() if not isinstance(v,str))).all()
    return row


def write_rows(path,rows):
    with open(path,'x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    from time import time
    start=time()
    calibration=[]
    for seed in range(81000,81008):
        for case in CASES[:2]:
            inputs=stream(seed,case)
            for arm in ARMS:
                for rate in RATES:
                    calibration.append(trial(inputs,seed,case,arm,rate))
    write_rows('calibration.csv',calibration)
    selected={}
    for arm in ARMS:
        def score(rate):
            rows=[r for r in calibration if (r['arm'],r['rate'])==(arm,rate)]
            return (sum(r['old_acq']>.005 for r in rows),sum(r['hit']==97 for r in rows),
                    sum(r['old_target']>.005 for r in rows),sum(r['hit'] for r in rows),rate)
        selected[arm]=min(RATES,key=score)
    with open('selection.json','x') as f:
        json.dump(selected,f,indent=2)
    print('Calibration frozen',selected,flush=True)
    rows=[]
    with gzip.open('curves.csv.gz','xt',compresslevel=3,newline='') as f:
        writer=csv.writer(f)
        writer.writerow(('seed','case','arm','rate','update','old','new','promotion'))
        for seed in range(82000,82032):
            for case in CASES:
                inputs=stream(seed,case)
                # Cyclic order avoids giving one arm a fixed timing position.
                for arm in np.roll(ARMS,seed%len(ARMS)):
                    for rate in sorted({.02,selected[arm]}):
                        rows.append(trial(inputs,seed,case,str(arm),rate,writer))
    write_rows('evaluation.csv',rows)
    with open('runtime.json','x') as f:
        json.dump(dict(seconds=time()-start,numpy=np.__version__,blas_threads=os.environ.get('OPENBLAS_NUM_THREADS')),f)
    print('Complete',len(rows),flush=True)


if __name__=='__main__':
    if any(Path(f).exists() for f in ('calibration.csv','evaluation.csv','curves.csv.gz','selection.json','runtime.json')):
        raise SystemExit('Use an empty output directory')
    main()
