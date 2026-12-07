"""Run one fresh GPU shard, followed by its historical CPU diagnostic shard."""
import csv
import gzip
import json
import math
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gates import GATES, JointNomination, previous, torch


class Windows:
    def __init__(self, data, writer, seed, arm):
        self.axes, self.teacher = data[3:5]
        self.writer, self.seed, self.arm = writer, seed, arm

    def risk(self, step, g, w):
        p = g.candidate[:, 0]
        u, b, v = self.axes @ p
        a, weak, new = self.teacher
        if step <= 96:
            target = u*a + 10*b*weak
            denom = u*u + 100*b*b
        else:
            target = (u+v)*new + 10*b*weak
            denom = (u+v)**2/2 + 200*b*b
        err = float((w @ p-target).square().mean())/2
        return err*float((g.cov @ g.coordinate).square().sum()), err/float(denom)

    def pre(self, step, g, w):
        if step % 12 == 9:
            self.ref = self.pop = 0.
        r, p = self.risk(step, g, w)
        self.ref += r/4
        self.pop += p/4

    def post(self, step, g, w, upper, accepted):
        r, p = self.risk(step, g, w)
        self.writer.writerow((self.seed,self.arm,step,int(g.energy>=.5*g.expected),upper,
                              self.ref,self.pop,r,p,int(accepted)))


def replay(data, seed, arm, row, logger):
    events = json.loads(row['promotions'])
    limit = max(96, events[0][0]) if events else 1120
    cls = type('Audited', (GATES[arm],), {'report': Windows(data,logger,seed,arm)})
    got, _ = previous.trial(data,seed,'main',96,'white',horizon=limit-96,partial_cls=cls)
    expected = [e for e in events if e[0] <= limit]
    actual = json.loads(got['promotions'])
    assert [e[0] for e in expected] == [e[0] for e in actual]
    for a,b in zip(expected,actual):
        assert all(math.isclose(x,y,abs_tol=1e-9) for x,y in zip(a[1:],b[1:]) if x is not None)
    assert math.isclose(row['Lu_switch'], got['Lu_switch'],abs_tol=1e-10)


def cohort(part, historical):
    prefix = 'history_' if historical else ''
    device = torch.device('cpu' if historical else 'cuda:0')
    start = 100000 if historical else 110000
    arms = ['base','drift','response']
    if not historical:
        arms.append('adam')
    with open(prefix+'evaluation.csv','x',newline='') as table, open(prefix+'windows.csv','x',newline='') as log, gzip.open(prefix+'curves.csv.gz','xt',newline='',compresslevel=2) as trace:
        logger = csv.writer(log)
        logger.writerow('seed arm step energy_ok upper mean_reference mean_population write_reference write_population accepted'.split())
        curves = csv.writer(trace)
        curves.writerow('seed arm step Lu Lw Lnew slots'.split())
        writer = None
        for seed in range(start+part,start+64,2):
            data = previous.stream(seed,'main',96,device)
            order = arms.copy()
            random.Random(seed).shuffle(order)
            for arm in order:
                cls = GATES.get(arm) if arm in ('response','drift') else JointNomination
                method = 'adam' if arm=='adam' else 'white'
                row, points = previous.trial(data,seed,'main',96,method,horizon=1024,partial_cls=cls)
                row['arm'] = arm
                if writer is None:
                    writer = csv.DictWriter(table,fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                curves.writerows((seed,arm,*p) for p in points)
                if arm!='adam':
                    replay(data,seed,arm,row,logger)
            table.flush()
            log.flush()
            print(prefix+str(seed),flush=True)


if __name__=='__main__':
    assert not any(Path.cwd().iterdir())
    torch.set_num_threads(1)
    previous.H = 1536
    part = int(os.environ['RUN_PART'])
    assert part in (0,1)
    Path('runtime.json').write_text(json.dumps(dict(gpu=6+part,device=torch.cuda.get_device_name(),
                                                   torch=torch.__version__,cuda=torch.version.cuda)))
    cohort(part,False)
    cohort(part,True)
