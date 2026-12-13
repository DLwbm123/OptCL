"""Secondary arithmetic on saved predictions. No tuning or new decision tests."""
from analyze import cfg, out, save, models
import csv
from statistics import median


def compare(name, data):
    eps = cfg["loss_eps"]
    group = [r for r in data if abs(r["truth"]) > eps]
    def corrected(r, a, b):
        return (r[a]>0) != (r["truth"]>0) and (r[b]>0) == (r["truth"]>0)
    ans = dict(group=name, n=len(group))
    for a, b in [('fixed','static'),('static','dynamic'),('dynamic','guard'),
                 ('dynamic','full'),('dynamic','local')]:
        prefix = a + '_' + b
        ans[prefix+'_corrected'] = sum(corrected(r, a, b) for r in group)
        ans[prefix+'_lost'] = sum(corrected(r, b, a) for r in group)
    for k in ('truth', 'local', 'fixed', 'dynamic'):
        ans[k+'_abs_median'] = median(abs(r[k]) for r in group) if group else None
    ans['transport_abs_median'] = median(abs(r['dynamic']-r['static']) for r in group) if group else None
    ans['finite_term_abs_median'] = median(abs(r['static']-r['fixed']) for r in group) if group else None
    ans['inside_seen_disagree'] = sum((r['inside']>0) != (r['truth']>0) and
                                       abs(r['inside'])>eps for r in group)
    return ans


if __name__ == '__main__':
    with (out/'probes.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['probe'] != 'radial']
    for r in rows:
        for k in cfg['arms'] + ['truth', 'inside', 'radius']:
            r[k] = float(r[k])
    save('changes', [compare(k, [r for r in rows if r['model']==k]) for k in models] +
         [compare(str(a), [r for r in rows if r['radius']==a]) for a in cfg['radii']])
