"""Run with the same environment as the parent study from a fresh results directory."""
from pathlib import Path
from time import perf_counter

import numpy as np

# A different module name avoids shadowing this entry point.
from importlib.util import module_from_spec, spec_from_file_location
spec=spec_from_file_location('matrix_study',Path(__file__).resolve().parents[1]/'run.py')
study=module_from_spec(spec)
spec.loader.exec_module(study)


class Cached(study.Optimizer):
    def promote(self,w,basis):
        super().promote(w,basis)
        self.anchor=w @ basis
        if self.arm=='shared':
            inv=1/(np.sqrt(self.v/(1-.999**self.t))+1e-8)
            scaled=inv.mean(axis=0)[:,None]*basis
            gram=basis.T @ scaled
            ridge=.1*np.trace(gram)/len(gram)
            self.correction=np.linalg.solve(gram+ridge*np.eye(len(gram)),scaled.T).T
        else:
            self.correction=basis/1.1

    def step(self,w,x,y):
        if self.basis is None:
            super().step(w,x,y)
            return
        # Use the original unconstrained Adam update in place; then correct the
        # provisional response. The observer was released at promotion.
        basis=self.basis
        self.basis=None
        super().step(w,x,y)
        self.basis=basis
        w -= (w @ basis-self.anchor) @ self.correction.T


def main():
    if Path('evaluation.csv').exists():
        raise SystemExit('Use an empty output directory')
    rows=[]
    start=perf_counter()
    arms=('adam','anchor','shared','soft_euclidean')
    for seed in range(83000,83032):
        for case in study.CASES:
            inputs=study.stream(seed,case)
            for arm in np.roll(arms,seed%4):
                cls=Cached if arm in ('shared','soft_euclidean') else study.Optimizer
                rows.append(study.trial(inputs,seed,case,str(arm),.02,optimizer_cls=cls))
    study.write_rows('evaluation.csv',rows)
    print('Complete',len(rows),'cells in',round(perf_counter()-start,2),'seconds')


if __name__=='__main__':
    main()
