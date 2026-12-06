"""Report paired recovery and same-state decisions on the locked evaluation set."""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'quadratic_v04'))
from summarize import interval, values


def main():
    with Path('streams.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 8192
    lines = ['# Three-batch follow-up', '',
             'Each cell uses 256 paired streams. Negative differences in cumulative 32-step population loss favor three batches. Intervals are marginal paired 95% t intervals.', '',
             '| Geometry | Event | Protect | Old RMS | Single | Three | Three minus single | Three minus protect |',
             '|---|---|---:|---:|---:|---:|---|---|']
    diag = ['## Intervention diagnostics', '',
            'Early counts streams with an alert in the first six steps. False counts streams with a false-direction alert in 32 steps. Gain is mean summed within-state advantage of selected fresh steps. Old loss is evaluated on the initial quadratic at the end.', '',
            '| Geometry | Event | Policy | Early | False | Better steps | Worse steps | Missed steps | Gain | Old loss |',
            '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for geometry in ('iso','rank1'):
        for case in ('static','variance','reverse','joint'):
            losses = {}
            for arm in ('protect','old_rms','batch','batch_three'):
                group = [r for r in rows if (r['geometry'],r['case'],r['arm']) == (geometry,case,arm)]
                assert [int(r['seed']) for r in group] == list(range(63000,63256))
                losses[arm] = values(group,'loss_sum')
                counts = [str(int(values(group,k).sum())) for k in
                          ('early_alert','false_direction_event','better','worse','missed')]
                extra = [f'{np.mean(values(group,k)):.5f}' for k in ('selected_gain','end_old_loss')]
                diag.append('| '+' | '.join([geometry,case,arm,*counts,*extra])+' |')
            cells = [geometry, case, *[f'{x.mean():.4f}' for x in losses.values()]]
            cells.extend(interval(losses['batch_three']-losses[arm]) for arm in ('batch','protect'))
            lines.append('| '+' | '.join(cells)+' |')
    Path('results.md').write_text('\n'.join(lines+['']+diag)+'\n')


if __name__ == '__main__':
    main()
