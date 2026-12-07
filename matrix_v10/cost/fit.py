"""From a fresh output directory, run this file with one BLAS thread."""
import csv
import gzip
from pathlib import Path
from time import perf_counter

import numpy as np
from run import Cached, study


class FitGate(Cached):
    demand_limit=.01

    def step(self,w,x,y):
        if self.previous is not None:
            residual=x @ w.T-y
            self.relative_error=np.sum(residual*residual)/(np.sum(y*y)+1e-12)
        super().step(w,x,y)

    def window_signal(self,w,raw):
        return self.relative_error

    def state_bytes(self):
        return super().state_bytes()+8


def main():
    start=perf_counter()
    rows=[]
    arms=('adam','soft_euclidean','fit')
    classes=(study.Optimizer,Cached,FitGate)
    if Path('evaluation.csv').exists():
        raise SystemExit('Use an empty output directory')
    with gzip.open('curves.csv.gz','xt',compresslevel=3,newline='') as f:
        curves=csv.writer(f)
        curves.writerow(('seed','case','arm','rate','update','old','new','promotion'))
        for seed in range(84000,84032):
            for case in study.CASES:
                inputs=study.stream(seed,case)
                for i in np.roll(range(3),seed%3):
                    rows.append(study.trial(inputs,seed,case,arms[i],.02,curves,classes[i]))
    study.write_rows('evaluation.csv',rows)
    print('Complete',len(rows),'cells in',round(perf_counter()-start,2),'seconds')


if __name__=='__main__':
    main()
