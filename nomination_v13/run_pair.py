"""Run from an empty shard directory with one visible GPU and RUN_PART=0 or 1."""
import csv
import gzip
import json
import math
import os
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'validation_v12'))
from study import Joint, previous


class JointNomination(Joint):
    def nomination_moment(self, z, e):
        if z.shape[1] == 1:
            return super().nomination_moment(z, e)
        return (torch.linalg.pinv(z) @ e).T @ self.cov


class SecondSlot:
    """Audit only the four validation batches preceding an actual second write in B."""

    def __init__(self, data, step):
        self.x, self.y, _, self.axes, self.teacher, _ = data
        self.step = step
        self.conditional = []
        self.noisy = []
        self.population = []
        self.row = {}

    def __call__(self, t, w, mem):
        if t < self.step - 4:
            return
        if t == self.step:
            assert mem.u.shape[1] == 2
            self.row['weak_loss_post'] = float(previous.losses(w, self.axes, self.teacher)[1])
            return
        assert mem.u.shape[1] == 1
        x = self.x[t]
        # The synthetic B stream contains 8 pure weak and 8 mixed examples.
        # Classify by the larger input projection to avoid roundoff at zero.
        strong, weak = (x @ self.axes[:2].T).T
        active = weak.abs() > strong.abs()
        assert int(active.sum()) == len(x) // 2
        h = weak[active, None] / .1
        clean = h * self.teacher[1]
        pred = x[active] @ w.T
        self.conditional.append(float(.5 * (pred - clean).square().mean()))
        self.noisy.append(float(.5 * (pred - self.y[t, active]).square().mean()))
        self.population.append(float(previous.losses(w, self.axes, self.teacher)[1]))
        if t == self.step - 1:
            z = (x - (x @ mem.u) @ mem.u.T) @ mem.basis
            score = mem.validation_risk(z, x @ w.T - self.y[t], z @ mem.coordinate)
            mean = mem.mean + score / 4
            se = math.sqrt(max(0., mem.squares + score**2 - 4 * mean**2) / 12)
            self.row = dict(step=self.step, weak_overlap=float((self.axes[1] @ mem.candidate[:, 0])**2),
                            gate_mean=mean, gate_upper=mean + 2 * se,
                            active_clean=sum(self.conditional) / 4, active_noisy=sum(self.noisy) / 4,
                            weak_loss_pre=sum(self.population) / 4)
            assert self.row['gate_upper'] <= .0025


def main():
    assert not any(Path.cwd().iterdir())
    torch.set_num_threads(1)
    part = int(os.environ['RUN_PART'])
    assert part in (0, 1)
    device = torch.device('cuda:0')
    previous.H = 1536
    Path('runtime.json').write_text(json.dumps(dict(physical_gpu=6+part, gpu=torch.cuda.get_device_name(),
                                                   torch=torch.__version__, cuda=torch.version.cuda)))
    with open('evaluation.csv', 'x', newline='') as out, open('second.csv', 'x', newline='') as log, gzip.open('curves.csv.gz', 'xt', newline='', compresslevel=2) as trace:
        writer = None
        fields = 'seed arm step weak_overlap gate_mean gate_upper active_clean active_noisy weak_loss_pre weak_loss_post'.split()
        audit_writer = csv.DictWriter(log, fieldnames=fields)
        audit_writer.writeheader()
        cw = csv.writer(trace)
        cw.writerow(('seed', 'arm', 'step', 'Lu', 'Lw', 'Lnew', 'slots'))
        for seed in range(100000+part, 100064, 2):
            data = previous.stream(seed, 'main', 96, device)
            arms = ['adam', 'original', 'joint']
            random.Random(seed).shuffle(arms)
            for arm in arms:
                cls = JointNomination if arm == 'joint' else Joint
                method = 'adam' if arm == 'adam' else 'white'
                row, curve = previous.trial(data, seed, 'main', 96, method, horizon=1024, partial_cls=cls)
                row['arm'] = arm
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                cw.writerows((seed, arm, *point) for point in curve)
                events = json.loads(row['promotions'])
                if len(events) == 2 and events[1][0] > 96:
                    step = events[1][0]
                    audit = SecondSlot(data, step)
                    replay, _ = previous.trial(data, seed, 'main', 96, method, horizon=step-96, partial_cls=cls, audit=audit)
                    assert json.loads(replay['promotions']) == events
                    assert math.isclose(audit.row['weak_loss_post'], curve[step][2], abs_tol=1e-12)
                    audit_writer.writerow(dict(seed=seed, arm=arm, **audit.row))
            out.flush()
            log.flush()
            print(seed, flush=True)


if __name__ == '__main__':
    main()
