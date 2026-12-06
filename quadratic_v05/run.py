"""Run the frozen three-batch extension on fresh paired streams."""
import csv
import importlib.util
from pathlib import Path

import numpy as np
from scipy.special import stdtr
from scipy.stats import chi2

base_path = Path(__file__).resolve().parent.parent / 'quadratic_v04' / 'run.py'
spec = importlib.util.spec_from_file_location('quadratic_base', base_path)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
CUTOFF = chi2.isf(.05 / 32, 6)


class ThreeBatch:
    def __init__(self, size):
        self.history = np.full((2, size), np.nan)

    def __call__(self, n, mean, se, norm, next_alignment):
        if n < 51:
            return np.zeros(len(mean), dtype=bool)
        ratio = np.divide(mean, se, out=np.zeros_like(mean), where=se > 0)
        ratio[(se == 0) & (mean < 0)] = -np.inf
        ratio[(se == 0) & (mean > 0)] = np.inf
        log_evidence = -2 * np.log(np.maximum(stdtr(base.B - 1, ratio), 1e-300))
        log_evidence[norm == 0] = np.nan
        alert = (mean < 0) & (self.history.sum(axis=0) + log_evidence > CUTOFF)
        self.history[0] = self.history[1]
        self.history[1] = log_evidence
        self.history[:, next_alignment <= 0] = np.nan
        return alert


if __name__ == '__main__':
    with Path('streams.csv').open('x', newline='') as handle:
        writer = None
        for geometry in range(2):
            for case in range(4):
                for start in range(63000, 63256, 32):
                    for row in base.simulate(geometry, case, range(start, start+32), ThreeBatch(32)):
                        if writer is None:
                            writer = csv.DictWriter(handle, fieldnames=row)
                            writer.writeheader()
                        writer.writerow(row)
                print('Completed condition', geometry, case, flush=True)
