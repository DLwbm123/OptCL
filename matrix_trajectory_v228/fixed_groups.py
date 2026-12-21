"""Readout with a fixed cohort before and after each switch. No model inputs."""
import math
from statistics import mean
if __package__:
    from .analyze import metrics
else:
    from analyze import metrics


def transitions(run):
    """Keep the cohort fixed across each switch. Rates use all images, in percent."""
    out = []
    for t, stage in enumerate(run["stages"]):
        grid = stage["grid"]
        assert len(grid) == t+1
        for j, g in enumerate(grid):
            assert g["task"] == j+1 and g["n"] == 1000
            assert g["within"] == g["hits"] + g["cross"]
            assert g["cross"] == sum(g["lost_to"]) == g["current"] + g["old"] + g["future"]
            assert g["current"] == g["lost_to"][t]
            assert math.isclose(g["hits"]/g["n"], stage["all"][j], abs_tol=1e-7)
        new = grid[-1]
        row = dict(task=t+1, learn=new["hits"]/10, learn_within=new["within"]/10,
                   new_to_old=new["old"]/10, new_to_future=new["future"]/10)
        if t:
            before = run["stages"][t-1]["grid"]
            old = grid[:-1]
            def change(key):
                return mean((a[key]-b[key])/10 for a,b in zip(before, old, strict=True))
            loss, within, cross = change("hits"), change("within"), -change("cross")
            to_new = mean((b["lost_to"][t]-a["lost_to"][t])/10
                          for a,b in zip(before, old, strict=True))
            assert abs(loss-within-cross) < 1e-8
            row.update(old_before=mean(g["hits"]/10 for g in before),
                       old_after=mean(g["hits"]/10 for g in old), old_loss=loss,
                       within_loss=within, cross_rise=cross, to_new_rise=to_new,
                       other_cross_change=cross-to_new)
        out.append(row)
    return out


def summary(run, curve):
    v = metrics(run)
    v.update(learn_within=mean(r["learn_within"] for r in curve),
             new_to_old=mean(r["new_to_old"] for r in curve),
             second_within=curve[1]["learn_within"], second_to_old=curve[1]["new_to_old"])
    for k in ("old_before","old_loss","within_loss","cross_rise","to_new_rise","other_cross_change"):
        v["last_"+k] = curve[-1][k]
    return v
