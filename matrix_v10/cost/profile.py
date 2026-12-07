"""CPU workload profile. Supply an arm and stream repetition index on stdin."""
import csv
import resource
import sys
from time import perf_counter

from fit import FitGate, study

arm, repeat=input().split()
if arm not in ('adam','fit'):
    raise ValueError('Unknown arm')
cls=FitGate if arm=='fit' else study.Optimizer
writer=csv.writer(sys.stdout)
for seed in range(84000,84032):
    for case in ('on','off'):
        batches,warm,axes,teacher,new,target=study.stream(seed,case)
        w=study.np.zeros((study.M,study.D))
        opt=cls(arm,.02)
        def new_loss():
            return .5*study.np.mean((w @ new-target)**2)
        start=perf_counter()
        for x,y in batches[:warm]:
            opt.step(w,x,y)
        switch=perf_counter()
        hit=0
        while hit<96 and new_loss()>.10:
            opt.step(w,*batches[warm+hit])
            hit+=1
        stop=perf_counter()
        writer.writerow([arm,repeat,seed,case,hit,(stop-start)*1000,(stop-switch)*1000,
                         resource.getrusage(resource.RUSAGE_SELF).ru_maxrss])
