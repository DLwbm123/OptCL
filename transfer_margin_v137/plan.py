"""Replace the protective gradient and its budget only."""
import runpy
from functools import partial
import torch
from common import cfg, invoke
from solve import choose

shared=runpy.run_path("../transfer_guard_v136/plan.py")


def margin(z,y):
    # Negative log odds, stable even when exp(z_y) dominates.
    target=y[:,None]
    others=z.scatter(1,target,float("-inf"))
    return (others.logsumexp(-1)-z.gather(1,target).flatten()).mean()


def solve(a,b,u,r):
    tie=r.to(a)
    rows={}
    for label,x in (("safe",a),("plain",a),("random",tie),("uniform",u)):
        rate=0. if label=="plain" else cfg["reserve"]
        budget=rate*b.abs().sum()
        s,dual=choose(x,b,tie,budget)
        assert b@s<=-budget and (s.abs()==1).all()
        rows[label]=dict(s=s.to("cpu",torch.int8),dual=dual,new=float(b@s),
                         proxy=float(a@s),required=float(budget))
    return rows


if __name__=="__main__":
    assert cfg["objective"]=="mean_log_odds"
    invoke(partial(shared["plan"],protect=margin,solver=solve),"select")
