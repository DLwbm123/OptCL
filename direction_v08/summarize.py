"""Summarize the locked evaluation and report paired intervals on joint hits."""
import csv
from pathlib import Path

import numpy as np
from scipy.stats import t


def interval(values):
    n = len(values)
    if n < 2:
        return f'— ({n})'
    mean = np.mean(values)
    margin = t.ppf(.975,n-1)*np.std(values,ddof=1)/np.sqrt(n)
    return f'{mean:+.5f} [{mean-margin:+.5f}, {mean+margin:+.5f}] ({n})'


def report():
    with Path('streams.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 256*3*2*5
    groups = {}
    for r in rows:
        groups.setdefault((r['scenario'],r['track'],r['arm']),[]).append(r)
    lines = ['# Online direction-estimation results', '',
             'Each cell uses 256 paired streams. Matched old loss is measured at the first crossing of new excess loss 0.10. The reach and revisit columns are mean numbers of updates, with misses capped at 97 and 33. The axis column measures squared alignment with the old direction that interferes with the new task, before switching. The final column counts how often the learned policy applied its projection during the new stage, summed across seeds.', '',
             '| Scenario | Track | Policy | Switch old loss | Matched old loss | Coverage | Reach | Revisit | Axis | Projections |',
             '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    contrasts = ['', '## Paired differences in matched old loss', '',
                 'Negative favors the selective estimator. Intervals are marginal 95% paired t intervals on seeds that reached the target under both policies. Interpret cells below 95% joint coverage as descriptive.', '',
                 '| Scenario | Track | Selective minus momentum (n) | Selective minus Adam (n) |',
                 '|---|---|---|---|']
    for (scenario,track,arm),group in groups.items():
        assert [int(r['seed']) for r in group] == list(range(69000,69256))
        def col(key):
            return np.array([float(r[key]) for r in group])
        outcome = col('matched_old')
        seen = np.isfinite(outcome)
        values = [scenario, track, arm, f"{col('switch_old').mean():.6f}",
                  f'{outcome[seen].mean():.6f}' if seen.any() else '—', str(seen.sum()),
                  f"{col('reach').mean():.2f}", f"{col('revisit').mean():.2f}"]
        if group[0]['alignment']:
            values.extend([f"{col('alignment').mean():.4f}",str(int(col('interventions').sum()))])
        else:
            values.extend(['—','—'])
        lines.append('| '+' | '.join(values)+' |')
        if arm=='selective':
            cells = [scenario,track]
            for comparator in ('momentum','adam'):
                other = [float(r['matched_old']) for r in groups[scenario,track,comparator]]
                diff = outcome - other
                cells.append(interval(diff[np.isfinite(diff)]))
            contrasts.append('| '+' | '.join(cells)+' |')
    Path('results.md').write_text('\n'.join(lines+contrasts)+'\n')


if __name__ == '__main__':
    report()
