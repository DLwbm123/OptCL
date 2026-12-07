"""Matched privileged diagonal control; no feedback to the frozen confirmation pipeline."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from data import World, digest
from methods import evaluate, update
from solver import diagonal, quadratic

def main():
    out=Path('results')
    with gzip.open(out/'oracle_diagonal.csv.gz','wt') as f:
        w=csv.writer(f)
        w.writerow(['seed','case','condition','norm_gain_oracle','norm_gain_diagonal','delta',
                    'true_risk_oracle','true_risk_diagonal','diagonal_fallback','update_hash'])
        for seed in list(range(220000,220256))+list(range(230000,230128)):
            conditions=[('main',i) for i in range(8)] if seed<230000 else [('angle30',5),('angle60',5)]
            for case,c in conditions:
                o,t=World(seed,c,case).generate()
                d,_=update('oracle',o,.02,'old',(.001,.001),t)
                # Derive the basis solely from measured subbatch gradients. Oracle inputs
                # are the same population moments/geometry used by the full oracle.
                z=o['z']; mean=z.mean(0)
                basis=np.linalg.eigh(np.einsum('lai,laj->ij',z,z))[1]
                fallback=0
                try:
                    p,_,_=diagonal(t['s'],t['s']+t['n'],t['h'],t['k'],basis,.02)
                    dd=quadratic(-mean@p,np.eye(4),t['k'],.02)[0]
                except (ArithmeticError,np.linalg.LinAlgError):
                    dd=np.zeros_like(d); fallback=1
                _,a,ra,_=evaluate(d,t); _,b,rb,_=evaluate(dd,t)
                w.writerow([seed,case,c,a,b,a-b,ra,rb,fallback,digest(dd)])
            if seed%32==0: print('diagnostic world',seed,flush=True)

if __name__=='__main__':
    main()
