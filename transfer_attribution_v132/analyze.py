"""Compare post-selection derivatives to the locked v131 endpoints."""
import csv
import json
from collections import Counter
from pathlib import Path
from math import isfinite

out = Path('results')
source = Path('../transfer_direction_v131/results')
lock = json.loads(Path('lock.json').read_text())
stages = ['unit', 'train', 'exact_train', 'fp32_entry', 'entry', 'local', 'all_classes']
chain = stages + ['finite']


def sign(x):
    return int(x > lock['eps']) - int(x < -lock['eps'])


def read(directory):
    return {int(p.stem[-2:]): json.loads(p.read_text())
            for p in sorted(directory.glob('pair-??.json'))}


def analyze():
    prev, records = read(source), read(out)
    assert list(prev) == list(range(1, 11))
    assert lock['pairs'] == list(records) == [
        i for i, r in prev.items() if r['choices']['direction']['alpha'] > 0]
    rows, flips, first, hits = [], {}, Counter(), Counter()
    errors = []
    for i, r in records.items():
        original = prev[i]
        assert r['checks'] and r['pair'] == i and r['split'] == 'development'
        assert all(r[k] == original[k] for k in ('seed', 'order', 'setting', 'split'))
        assert r['step'] == original['choices']['direction']['alpha']
        assert r['scores'] == {k: original['scores'][k] for k in ['rollback', 'direction']}
        d = r['derivatives']
        assert all(isfinite(v) for v in d.values())
        a, b = (r['scores'][k] for k in ('rollback', 'direction'))
        pred = original['predictions']
        err = max(abs(d['start_loss'] - a['loss']), abs(d['end_loss'] - b['loss']),
                  abs(d['restricted_loss'] - a['restricted']))
        errors.append(err)
        assert err < 2e-5
        assert abs(d['unit'] - (pred['direction']['signed'] - pred['rollback']['signed'])) < 1e-6
        assert d['finite'] == d['end_loss'] - d['start_loss']
        actual = sign(b['loss'] - a['loss'])
        assert sign(d['finite']) == actual == 1
        signs = {k: sign(d[k]) for k in chain + ['end_slope']}
        for k in stages + ['end_slope']:
            hits[k] += int(signs[k] == actual)
        earliest = next((k for k in stages if signs[k] == actual), 'none')
        first[earliest] += 1
        transitions = []
        for left, right in zip(chain, chain[1:]):
            key = left + '->' + right
            pair = flips.setdefault(key, {'up': [], 'down': [], 'unclear': []})
            if not signs[left] * signs[right]:
                pair['unclear'].append(i)
            elif signs[left] != signs[right]:
                pair['up' if signs[right] > 0 else 'down'].append(i)
                transitions.append(key)
        rows.append(dict(pair=i, model=r['setting'], seed=r['seed'], alpha=r['step'],
                         **{k: d[k] for k in chain + ['end_slope']},
                         sampling=d['exact_train'] - d['train'],
                         generalization=d['fp32_entry'] - d['exact_train'],
                         precision=d['entry'] - d['fp32_entry'],
                         displacement=d['local'] - d['entry'],
                         competition=d['all_classes'] - d['local'],
                         remainder=d['finite'] - d['all_classes'],
                         slope_change=d['end_slope'] - d['all_classes'],
                         first_agreement=earliest, flips=' '.join(transitions),
                         active=original['certificates']['direction']['active'],
                         loss_change_original=b['loss'] - a['loss']))
        terms = ['train', 'sampling', 'generalization', 'precision',
                 'displacement', 'competition', 'remainder']
        assert abs(sum(rows[-1][k] for k in terms) - d['finite']) < 1e-10
    summary = dict(n=len(records), max_loss_error=max(errors), hits=dict(hits),
                   at_least_six=[k for k in stages if hits[k] >= lock['agreement']],
                   first=dict(first), transitions=flips)
    with (out/'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    (out/'decision.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print(summary)


if __name__ == '__main__':
    analyze()
