"""Evaluation identities on paired max scores. All inputs are temporary in-memory arrays."""
from typing import NamedTuple
import numpy as np
import torch


class Record(NamedTuple):
    gap: np.ndarray
    tie_old: np.ndarray
    eligible: np.ndarray


def extract(z, y, cols, old_input):
    old,idx = z.index_select(1,cols).max(1)
    who_old = cols[idx]
    rest,who_rest = z.index_fill(1,cols,-torch.inf).max(1)
    assert torch.isin(y,cols).eq(old_input).all()
    delta = old.double()-rest.double()
    tie = who_old<who_rest
    win = (delta>0) | ((delta==0)&tie)
    assert torch.equal(torch.where(win,who_old,who_rest),z.argmax(1))
    eligible = (who_old if old_input else who_rest)==y
    return delta, tie, eligible


def predict(r, old_input, bias=0.):
    gap = r.gap+bias
    wins = (gap>0) | ((gap==0)&r.tie_old)
    return (wins==old_input)&r.eligible


def rank(a,b):
    assert len(a)>0 and len(b)>0
    s = np.sort(b)
    return 50.*float((np.searchsorted(s,a,"left")+np.searchsorted(s,a,"right")).mean())/len(s)


def separation(old,new,base_old,base_new):
    ao,an = old.eligible,new.eligible
    co,cn = ao&base_old.eligible,an&base_new.eligible
    eligible = rank(old.gap[ao],new.gap[an])
    return dict(auc=rank(old.gap,new.gap), common=rank(old.gap[co],new.gap[cn]),
        baseline_common=rank(base_old.gap[co],base_new.gap[cn]),
        n_old=int(co.sum()), n_new=int(cn.sum()), both=eligible*float(ao.mean())*float(an.mean()),
        eligible=eligible, conditional_old=100*float(ao.mean()),conditional_new=100*float(an.mean()))


def shifts(x, base, old, bias):
    raw = predict(x,old)
    hit = lambda p:100*float(p.mean())
    before = predict(base,old)
    return dict(n=len(raw),correct=int(raw.sum()),actual=hit(raw),
        delta=hit(raw)-hit(before), change=float((x.gap-base.gap).mean()),
        centered=hit(predict(x,old,-bias))-hit(before),
        placebo=hit(predict(base,old,bias))-hit(before),
        lost=int((before&~raw).sum()),won=int((~before&raw).sum()))
