"""Produce a Markdown report from the frozen per-stream output."""
import csv
from pathlib import Path

import numpy as np
from scipy.stats import t


def values(rows, key):
    return np.array([float(row[key]) for row in rows])


def interval(difference):
    margin = t.ppf(.975, len(difference)-1) * difference.std(ddof=1) / np.sqrt(len(difference))
    avg = difference.mean()
    return f'{avg:+.4f} [{avg-margin:+.4f}, {avg+margin:+.4f}]'


def write_report():
    with Path('streams.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2*4*4*256
    lines = ['# Projected quadratic updates', '',
             'Each scenario contains 256 paired streams. Cumulative loss sums the 32 post-event population losses. Negative paired differences favor the batch rule. Brackets give unadjusted 95% paired t intervals over streams.', '',
             '| Geometry | Event | Protect | Old RMS | Direction | Batch | Batch minus protect | Batch minus direction |',
             '|---|---|---:|---:|---:|---:|---|---|']
    diagnostics = ['## Selection diagnostics', '',
                   'The event and early columns count streams with any alert in 32 and 6 steps. False direction counts streams with an alert when the population gradient has nonnegative alignment with the pre-update momentum. Better, worse, and missed count steps using the two feasible candidates evaluated at the same state. Gain sums the within-step advantages of selected fresh steps and divides by the number of streams. Old loss evaluates the initial task at the final state.', '',
                   '| Geometry | Event | Policy | Event | Early | False direction | Better | Worse | Missed | Gain | Old loss |',
                   '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for geom in ('iso','rank1'):
        for case in ('static','variance','reverse','joint'):
            losses = {}
            for arm in ('protect','old_rms','direction','batch'):
                group = [r for r in rows if (r['geometry'],r['case'],r['arm']) == (geom,case,arm)]
                assert [int(r['seed']) for r in group] == list(range(61000,61256))
                losses[arm] = values(group,'loss_sum')
                counts = [int((values(group,'alerts') > 0).sum())]
                counts.extend(int(values(group,k).sum()) for k in ('early_alert','false_direction_event','better','worse','missed'))
                diagnostics.append('| ' + ' | '.join([geom,case,arm,*map(str,counts),
                    f"{values(group,'selected_gain').mean():.5f}", f"{values(group,'end_old_loss').mean():.5f}"])+' |')
            cells = [geom,case,*[f'{loss.mean():.4f}' for loss in losses.values()]]
            cells += [interval(losses['batch']-losses[other]) for other in ('protect','direction')]
            lines.append('| '+' | '.join(cells)+' |')
    Path('results.md').write_text('\n'.join(lines+['']+diagnostics)+'\n')


if __name__ == '__main__':
    write_report()
