"""Post hoc CPU replay of the first anchors whose archived post-write risk was high."""
import csv
import json
import math
import sys
from pathlib import Path

import torch
from run_pair import Joint, JointNomination, previous
from study import OldWindows


def main():
    torch.set_num_threads(1)
    previous.H = 1536
    fields = 'seed arm step gate_upper mean_risk last_pre_risk post_risk passed'.split()
    writer = csv.DictWriter(sys.stdout, fieldnames=fields)
    writer.writeheader()
    with Path('results/evaluation.csv').open() as f:
        for row in csv.DictReader(f):
            events = json.loads(row['promotions'])
            if not events or events[0][0] > 96 or events[0][3] <= .0025:
                continue
            seed, arm = int(row['seed']), row['arm']
            data = previous.stream(seed, 'main', 96, torch.device('cpu'))
            audit = OldWindows(data)
            cls = JointNomination if arm == 'joint' else Joint
            previous.trial(data, seed, 'main', 96, 'white', horizon=0, partial_cls=cls, audit=audit)
            win = next(w for w in audit.rows if w['stored'])
            step, overlap, _, risk = events[0]
            assert win['step'] == step and math.isclose(win['post_risk'], risk, abs_tol=1e-10)
            assert math.isclose(win['strong_overlap'], overlap, abs_tol=1e-10)
            writer.writerow(dict(seed=seed, arm=arm, step=step, gate_upper=win['upper'],
                                 mean_risk=win['mean_risk'], last_pre_risk=win['last_pre_risk'],
                                 post_risk=win['post_risk'], passed=row['passed']))


if __name__ == '__main__':
    main()
