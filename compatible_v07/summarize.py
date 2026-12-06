"""Summarize predeclared paired outcomes. Run beside streams.csv."""
import csv
from pathlib import Path

import numpy as np
from scipy.stats import t


def summarize():
    with open('streams.csv') as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 256*8
    methods = {}
    for row in rows:
        methods.setdefault(row['arm'], []).append(row)
    lines = ['# Compatible-task results', '',
             'Each policy continued from the same learned checkpoint in each of 256 independent rotations and sample streams. Lower old loss indicates better preservation at equal new progress. The delta column is paired against standard momentum at the primary new loss of 0.10, with a marginal 95% t interval. Each threshold column gives mean old loss and coverage. The budget column is the mean best new loss before first exceeding 0.02 old loss. Revisit counts updates to reach 0.005 old loss, with unsuccessful runs counted as 33.', '',
             '| Policy | Old at new 0.25 (n) | Old at new 0.10 (n) | Old at new 0.025 (n) | Delta at 0.10 [95% CI] | Budget new | Revisit / misses | Alerts on new task |',
             '|---|---:|---:|---:|---|---:|---:|---:|']
    ref = np.array([float(r['old010']) for r in methods['momentum']])
    for arm, group in methods.items():
        assert [int(r['seed']) for r in group] == list(range(67000,67256))
        def array(k):
            return np.array([float(r[k]) for r in group])
        cells = [arm]
        for k in ('old025','old010','old0025'):
            a = array(k)
            cells.append(f'{np.nanmean(a):.6f} ({np.isfinite(a).sum()})' if np.isfinite(a).any() else '— (0)')
        diff = array('old010') - ref
        diff = diff[np.isfinite(diff)]
        margin = t.ppf(.975,len(diff)-1)*diff.std(ddof=1)/np.sqrt(len(diff))
        cells.extend([f'{diff.mean():+.6f} [{diff.mean()-margin:+.6f}, {diff.mean()+margin:+.6f}]',
                      f"{array('budget_new').mean():.5f}",
                      f"{array('revisit').mean():.2f} / {(array('revisit')==33).sum()}",
                      str(int(array('alerts').sum()))])
        lines.append('| '+' | '.join(cells)+' |')
    switch = array('switch_old')
    lines += ['', f'Mean old excess loss at the fork was {switch.mean():.7f}. The oracle has access to the true old axis. Adam inherited the shared checkpoint and shadow moments. Coverage is conditional on reaching a target in 96 updates. These are regression losses.']
    Path('results.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    summarize()
