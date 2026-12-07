"""Dedicated single-step timing; no diagnostic truth or paired-input extraction in timed block."""
import csv
import time
import tracemalloc
import numpy as np
import torch
from methods import ARMS, ADAM, update
from data import World, host


def benchmark(out,lock):
    o,_=World(200012,3,'main').generate()
    timer=time.perf_counter
    # Independent training fixtures. These are inputs to the cost measurement only.
    def noise(*shape):
        return torch.randn(shape,device='cuda',dtype=torch.float64)
    torch.manual_seed(200013)
    z=noise(256,48,4)*.03
    hp=noise(256,4)
    old_inputs=noise(512,4)
    eye=torch.eye(4,device='cuda',dtype=torch.float64)
    def hv(e):
        return (e+hp.T@(hp@e)/256)/2
    def observe(name):
        drawn=z.mean(0)[None] if name in ADAM or name in ('ray','curvature','polar') else z.view(8,32,48,4).mean(1)
        h=o['h'] if name in ADAM else host(torch.stack([hv(e) for e in eye],dim=1))
        return dict(o,z=host(drawn),h=h)
    rows=[]
    for rep in range(9):
        rng=np.random.default_rng(151+rep)
        for a in rng.permutation([name for name in ARMS if name not in ('pilot','pilot_exact') and not name.startswith('oracle')]):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before=torch.cuda.memory_allocated()
            t=timer()
            # History establishment is a separate cold cost; unconstrained Adam needs no K.
            kh=o['k'] if a=='adam' else host(2*old_inputs.T@old_inputs/512)
            mid=timer()
            obs=observe(a); obs['k']=kh
            t2=timer()
            d,_=update(a,obs,.02,'old',lock['config'][a])
            executed=torch.as_tensor(d,device='cuda')
            torch.cuda.synchronize()
            t3=timer()
            peak=torch.cuda.max_memory_allocated()-before
            keys=['q']
            if a!='adam': keys+=['k']
            if a in ADAM or a=='ray': keys+=['mq','vq'] if a=='workspace' else ['ma','va']
            rows.append((a,rep,(mid-t)*1000,(t2-mid)*1000,(t3-t2)*1000,(t3-t)*1000,
                         sum(obs[k].nbytes for k in keys),peak,256,0 if a in ADAM else 4,0 if a=='adam' else 512))
    with (out/'cost.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['arm','rep','history_ms','observation_ms','host_stats_solve_and_transfer_ms','cold_step_ms',
                    'persistent_numeric_bytes','peak_cuda_increment_bytes','examples','hvp_calls','history_examples'])
        w.writerows(rows)
