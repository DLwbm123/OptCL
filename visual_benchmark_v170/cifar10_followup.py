"""Post hoc endpoint decomposition and task-count simulation. No access to images."""
from analyze import out,save
import csv
import random
from collections import Counter
from statistics import mean

def coverage(seed,extra):
    rng=random.Random(seed)
    seen=0
    store=[]
    tasks=[]
    for stage in range(1,6):
        entry=store.count(stage-1)
        selected=Counter()
        draws=0
        for _ in range(20):
            for start in range(0,10000,128):
                if stage>1:
                    selected.update(rng.sample(store,16))
                    draws+=1
                for _ in range(min(128,10000-start)):
                    seen+=1
                    if seen<=200:
                        store.append(stage)
                    else:
                        pos=rng.randint(0,seen-1)
                        if pos<200:
                            store[pos]=stage
        assert seen==200000*stage and len(store)==200
        if stage>1:
            assert draws==1580 and sum(selected.values())==draws*16
            tasks.append(dict(seed=seed,stage=stage,extra_boundary_draw=extra,
                              previous_at_entry=entry,previous_draws=selected[stage-1],
                              previous_per_batch=selected[stage-1]/draws,
                              previous_at_end=store.count(stage-1),old_per_batch=sum(selected[j] for j in range(1,stage))/draws))
            if extra:
                rng.sample(store,16)
    return tasks

def diagnostic():
    return [d for seed in range(1,6) for extra in (0,1) for d in coverage(seed,extra)]

def followup():
    runs=[r for r in csv.DictReader((out/"tasks.csv").open()) if r["bench"]=="CIFAR-10"]
    if len(runs)!=150:
        raise ValueError("All five matched pairs are needed")
    x={(r["optimizer"],int(r["seed"]),int(r["stage"]),int(r["task"])):100*int(r["hits"])/int(r["total"]) for r in runs}
    groups=[]
    for j in range(1,6):
        def at(step,arm):
            return mean(x[arm,seed,step,j] for seed in range(1,6))
        a,b="v169","FOGO"
        gain=at(j,a)-at(j,b)
        change=at(5,a)-at(5,b)
        groups.append(dict(task=j,new_first=at(j,a),reference_first=at(j,b),
                           new_next=at(j+1,a) if j<5 else "",reference_next=at(j+1,b) if j<5 else "",
                           switch_gap=at(j+1,a)-at(j+1,b)-gain if j<5 else "",
                           new_end=at(5,a),reference_end=at(5,b),ap_contribution=change/5))
    ap=next(float(v["ap"]) for v in csv.DictReader((out/"contrasts.csv").open()) if v["bench"]=="CIFAR-10")
    assert abs(sum(r["ap_contribution"] for r in groups)-ap)<1e-5
    save("switches",groups)
    # This only models the documented Python random calls. It cannot recover actual images or logits.
    save("reservoir-simulation",diagnostic())


if __name__=="__main__":
    followup()
