"""Descriptive follow-up only. Keep the two training seeds paired on each image."""
from collections import Counter, defaultdict
import csv
import math
from pathlib import Path
from analyze import prior, read, new, rules, out


def estimate(rows, weights):
    by = defaultdict(float)
    gap = 0.
    for (values, groups), w in zip(rows, weights, strict=True):
        if w == 0:
            continue
        m = sum(values)/len(values)
        gap += w*m
        for d, group in zip(values, groups, strict=True):
            by[group] += (d-m)*w/len(groups)
    assert abs(sum(by.values())) < 1.e-8
    n = len(by)
    return gap, n, math.sqrt(n/(n-1)*sum(v*v for v in by.values()))


def main():
    old = [prior.record(r)[2] for r in rules]
    current = [read(r)[2][1:] for r in rules]
    cells, questions = [], []
    for j, (task, images) in enumerate(zip(('old','last'), prior.order, strict=True)):
        d = [[int(a)-int(b) for a,b in zip(seed[0][j],seed[1][j],strict=True)]
             for seed in [old,current]]
        transitions = Counter(zip(*d,strict=True))
        for a in (-1,0,1):
            for b in (-1,0,1):
                cells.append(dict(metric=task,delta42=a,delta43=b,n=transitions[a,b]))
        assert sum(transitions.values()) == len(images)
        questions.append(([50*(a+b) for a,b in zip(*d,strict=True)], images))
    with (out/'seeds.csv').open() as f:
        targets = {r['metric']:float(r['delta']) for r in csv.DictReader(f) if r['seed']=='mean'}
    summary = []
    for name,w in [('old',(1.,0.)),('last',(0.,1.)),('ap',(.5,.5))]:
        d,m,se = estimate(questions,w)
        assert abs(d-targets[name]) < 1.e-6
        summary.append(dict(metric=name,images=m,delta=d,conditional_image_se=se))
    assert summary[-1]['images']==3596
    new.save('agreement.csv', cells)
    new.save('fixed_trajectories.csv', summary)
    print(summary)


if __name__ == '__main__':
    main()
