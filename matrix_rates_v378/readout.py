"""Descriptive interaction of response and EMA on matched training trajectories."""
import csv
import math
from pathlib import Path
from statistics import mean
import sys

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_validation_v365.analyze import write
from matrix_rates_v378.check import validate, out, units, rates, models, views


def lags(p):
    rows=[]
    for i,order in enumerate(p["orders"]):
        steps=[p["epochs"]*units[d] for d in order]
        for k in (100,300):
            weights=[0.]*4
            t=0
            for j,length in enumerate(steps):
                for _ in range(length):
                    t+=1
                    mix=1./min(t,k)
                    weights=[w*(1-mix) for w in weights]
                    weights[j]+=mix
            assert t==780 and t-steps[-1]>=k
            assert math.isclose(sum(weights),1.) and math.isclose(weights[-1],1.-(1.-1./k)**steps[-1])
            rows.append(dict(order=i,k=k,last=order[-1],last_steps=steps[-1],
                             **{d:w for d,w in zip(order,weights,strict=True)}))
    return rows


def interaction(p):
    with (out/"paired.csv").open() as f:
        d={(r["model"],r["policy"],int(r["seed"])):r for r in csv.DictReader(f) if r["group"]=="all"}
    rows=[]
    for m in models:
        for idx in (1,0,2):
            for v in views[1:]:
                for metric in ("ap","old","last","learn","end_loss"):
                    def z(key,s):
                        return float(d[m,key,s][metric])
                    pair=[]
                    for s in p["seeds"]:
                        raw=z(f"same_{idx}_raw",s)
                        ema=z(f"same_{idx}_{v}",s)
                        da=z(f"effect_adam_{idx}_{v}",s)
                        dr=z(f"effect_identity_{idx}_{v}",s)
                        assert abs((ema-raw)-(dr-da))<1e-8
                        pair.append(dict(raw_gap=raw,ema_gap=ema,adam_shift=da,
                                         response_shift=dr,interaction=ema-raw))
                    rows.append(dict(model=m,rate=idx,lr=rates[idx],view=v,metric=metric,
                                     **{name:mean(q[name] for q in pair) for name in pair[0]},
                                     negative=sum(q["interaction"] < -1e-9 for q in pair)))
    return rows


def main():
    p=validate()
    write(out/"ema_mass.csv",lags(p))
    write(out/"interactions.csv",interaction(p))


if __name__=="__main__":
    main()
