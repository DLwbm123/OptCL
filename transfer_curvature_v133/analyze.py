"""Recompute every criterion from published scalar summaries using Python 3.10+."""
import csv
import json
import math
from pathlib import Path
from statistics import mean
from itertools import product

out = Path('results')
cfg = json.loads(Path('lock.json').read_text())
models = cfg['settings']
arms = cfg['arms']


def read(name):
    return json.loads((out / name).read_text())


def save(table, rows):
    with (out / (table + '.csv')).open('w', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def summary(rows, arm, target='truth'):
    assert rows and all(math.isfinite(r[k]) for r in rows for k in (arm, target))
    eps = cfg['loss_eps']
    bad = [r for r in rows if r[target] > eps]
    good = [r for r in rows if r[target] < -eps]
    det = mean(r[arm] > 0 for r in bad) if bad else None
    keep = mean(r[arm] <= 0 for r in good) if good else None
    err = [abs(r[arm]-r[target]) for r in rows]
    return dict(arm=arm, n=len(rows), harmful=len(bad), helpful=len(good),
                detect=det, retain=keep, ba=(det+keep)/2 if bad and good else None,
                mae=mean(err), max_abs=max(err))


def groups(records, key, values, field=None):
    for value in values:
        yield str(value), [r for r in records if r[field or key] == value]


def summarize(groupset, key='truth'):
    return [dict(group=name, **summary(data, arm, key)) for name, data in groupset
            for arm in arms]


def analyze():
    worlds = read('worlds.json')
    expected = set(product(cfg['worlds'], range(cfg['world_count']), range(6), (-1, 1)))
    assert len(worlds) == len(expected)
    assert {(r['world'], r['seed_index'], r['probe'], r['sign']) for r in worlds} == expected
    syn = summarize(groups(worlds, 'world', cfg['worlds']))
    for r in syn:
        if ((r['group'] == 'rank2' and r['arm'] == 'dynamic') or
            (r['group'] != 'shift' and r['arm'] == 'full')):
            assert r['max_abs'] < 1e-10
    save('quadratic', syn)
    jobs = [(m, o, s) for o, s in cfg['pairs'] for m in models]
    assert len(list(out.glob('pair-??.json'))) == len(jobs)
    expected = set(product(cfg['probes'], cfg['radii'], (-1, 1)))
    trials, costs = [], []
    training = json.loads(Path('../transfer_pilot_v130/lock.json').read_text())
    for i, (m, order, seed) in enumerate(jobs, 1):
        job = read(f'pair-{i:02d}.json')
        assert job['pair'] == i and (m, order, seed) == (job['setting'], job['order'], job['seed'])
        assert job['split'] == cfg['split'] == 'development'
        assert job['steps'] == [training['language' if m == 'language' else 'vision']['steps']] * 2
        probes = job['tests']
        assert len(probes) == len(expected)
        assert {(r['probe'],r['radius'],r['sign']) for r in probes} == expected
        assert all(r['guard'] >= r['dynamic'] for r in probes)
        info = dict(pair=i, model=m, order=order, seed=seed)
        mem = job['memory']
        assert mem['guard'] == mem['parameters'] * (cfg['rank']+4) * 4
        assert mem['observations'] == (60 if m == 'language' else 40)
        costs.append(dict(**info, **mem, peak_mib=job['peak_mib'], **job['seconds']))
        trials.extend(dict(**info, **r) for r in probes)
    save('probes', trials)
    save('costs', costs)
    main = [r for r in trials if r['probe'] != 'radial']
    assert len(main) == 144 and len(trials) == 168
    sets = [('main', main)] + list(groups(main, 'model', models))
    sets += list(groups(main, 'pair', range(1, len(jobs)+1)))
    sets += list(groups(main, 'radius', cfg['radii']))
    sets += list(groups(trials, 'probe', cfg['probes']))
    table = summarize(sets)
    save('summary', table)
    image = [r for r in main if r['model'] != 'language']
    save('inside', summarize([('images', image)] + list(groups(image, 'model', models[:2])),
                             'inside'))
    save('seen', summarize([('images', image)]))
    decision = {}
    by_group = {r['group']:r for r in table if r['arm']=='dynamic'}
    pairs = [by_group[str(i)] for i in range(1, len(jobs)+1)]
    adequate = all(r['harmful']+r['helpful'] >= cfg['minimum'] and r['ba'] is not None
                   for r in pairs)
    adequate &= all(min(by_group[m]['harmful'], by_group[m]['helpful']) >= 6 for m in models)
    overall = {r['arm']:r for r in table if r['group']=='main'}
    dyn, guard = overall['dynamic'], overall['guard']
    decision['coverage'] = adequate
    if dyn['ba'] is not None:
        margins = {k:dyn['ba']-overall[k]['ba'] for k in ('fixed','diagonal','lowrank','static')}
        decision['margins'] = margins
        decision['dynamic'] = bool(adequate and dyn['ba'] >= cfg['ba'] and
                                   min(margins.values()) + 1e-12 >= cfg['margin'] and
                                   all(by_group[m]['ba'] >= cfg['per_model'] for m in models))
        decision['guard'] = bool(adequate and
                                 guard['detect']-dyn['detect']+1e-12 >= cfg['guard_margin'] and
                                 dyn['retain']-guard['retain'] <= cfg['guard_cost']+1e-12 and
                                 guard['ba'] >= dyn['ba']-1e-12)
    else:
        decision.update(dynamic=False, guard=False)
    decision['advance'] = decision['dynamic'] and decision['guard']
    (out/'decision.json').write_text(json.dumps(decision, indent=2, allow_nan=False)+'\n')
    print(decision)


if __name__ == '__main__':
    analyze()
