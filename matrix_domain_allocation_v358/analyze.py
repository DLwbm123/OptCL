"""Validate all records before paired analysis. Runs offline with the standard library."""
import csv
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from matrix_domain_allocation_v358.study import validate, out, read, check_record

metrics = ("ap","old","end_loss","learn","last","worst","worst_old","af","first",
           "old_at2","new_at2","first_drop")
costs = ("time","training","switching","peak_mib","working_mib","state_mib",
         "motion_rms","work","correction_rate","rank_mean")
t95 = 2.570582  # two-sided 95%, five degrees of freedom


def score(r):
    x = [[100*h/n for h,n in zip(s["hits"],s["total"],strict=True)] for s in r["stages"]]
    final = x[-1]
    d = dict(ap=mean(final),old=mean(final[:-1]),first=final[0],last=final[-1],
             learn=mean(row[-1] for row in x),worst=min(final),worst_old=min(final[:-1]),
             end_loss=mean(x[j][j]-final[j] for j in range(3)),
             af=mean(max(row[j] for row in x[j:])-final[j] for j in range(3)),
             old_at2=x[1][0],new_at2=x[1][1],first_drop=x[0][0]-x[1][0])
    assert abs(d["ap"]-d["learn"]+.75*d["end_loss"]) < 1.e-10
    return d


def audit(blocks,rule,first,tol):
    """Audit each allocation against the statistics of this branch, before merging."""
    rank, changes, reference, moved, reorder = [], 0, 0., 0., 0.
    max_carried_error = max_trace_error = max_spectrum_error = 0.
    for b in blocks:
        sig = b["singular"]
        energy = sum(s*s for s in sig)
        assert len(sig) == min(b["rows"],b["cols"]) and min(sig)>=0 and sig == sorted(sig)
        assert math.isclose(energy,b["energy"],abs_tol=1.e-10,rel_tol=1.e-7)
        rank.append(energy**2/sum(s**4 for s in sig) if energy else 0.)
        e = b["endpoint"]
        assert len(e) == min(8,max(1,len(sig)//4)) and min(e)>=0.
        if rule == "none":
            assert "carried" not in b and not any(b["left"]+b["right"])
            continue
        if rule == "endpoint":
            assert b["left"] == b["right"] == e
            continue
        own_delta = own_reorder = 0.
        for side,k in enumerate(("left","right")):
            before,actual = b["original_"+k],b[k]
            total = sum(before)
            assert min(before+actual)>=0. and len(actual)==len(before)==len(e)
            reference += total
            expected = before if rule == "true" else sorted(before)
            if rule == "trace":
                expected = [x*total/sum(e) if sum(e) else 0. for x in e]
            assert max(abs(x-y) for x,y in zip(actual,expected)) <= tol
            max_trace_error = max(max_trace_error,abs(total-sum(actual)))
            err = max(abs(x-y) for x,y in zip(sorted(actual),sorted(before)))
            max_spectrum_error = max(max_spectrum_error,err)
            own_delta += sum(abs(x-y) for x,y in zip(actual,before))
            own_reorder += sum(abs(x-y) for x,y in zip(sorted(before),before))
            if first:
                vals = b["carried_spectrum"][side]
                delta = max(abs(x-y) for x,y in zip(sorted(vals),sorted(actual),strict=True))
                max_carried_error = max(max_carried_error,delta)
        assert abs(own_delta-b["change_l1"]) <= tol and abs(own_reorder-b["reorder_l1"]) <= tol
        changes += int(own_delta>tol)
        moved += own_delta
        reorder += own_reorder
    assert max_trace_error<=tol and (rule=="trace" or max_spectrum_error<=tol)
    assert max_carried_error<=1.e-5
    return dict(rank_mean=mean(rank),carried_error=max_carried_error if first and reference else None,
                trace_error=max_trace_error if reference else None,
                spectrum_error=max_spectrum_error if reference else None,
                changed_blocks=changes if reference else None,
                allocated_mass=sum(sum(b["left"]+b["right"]) for b in blocks),
                reference_mass=reference if rule in ("true","trace","sorted") else None,
                moved_fraction=.5*moved/reference if reference else None,
                reordered_fraction=.5*reorder/reference if reference else None)


def read_all(p):
    runs,cells,checks = [],[],[]
    base = None
    for i,job in enumerate(p["jobs"]):
        r = read(out/f"run-{i}.json")
        check_record(p,i,r,base)
        if i%5 == 0:
            base = r
        tag = dict(row=i,model=r["model"],order=r["order"],seed=r["seed"],rule=r["rule"])
        rows = []
        for j,s in enumerate(r["stages"]):
            for k,(h,n) in enumerate(zip(s["hits"],s["total"],strict=True)):
                cells.append(dict(**tag,stage=j+1,task=k+1,domain=r["sequence"][k],hits=h,total=n,
                                  percent=100*h/n))
            a = s["checks"]
            q = a["totals"]
            d = audit(a["allocation"],tag["rule"],j==0,p["allocation_atol"])
            rows.append(dict(**tag,stage=j+1,domain=r["sequence"][j],nparam=s["nparam"],
                             steps=s["steps"],training=s["loop"],switching=s["switch"],
                             peak_mib=s["peak"]/2**20,working_mib=a["working_bytes"]/2**20,
                             state_mib=s["state"]/2**20,**q,**d,
                             motion_rms=math.sqrt(q["motion_sq"]/s["steps"]),
                             correction_rate=q["active_correction"]/q["count"]))
        checks.extend(rows)
        t = lambda k: sum(v[k] for v in rows)
        costs_row = dict(time=r["elapsed"],training=t("training"),switching=t("switching"),
                         motion_rms=math.sqrt(t("motion_sq")/t("steps")),work=t("work"),
                         correction_rate=t("active_correction")/t("count"),rank_mean=t("rank_mean")/4)
        for name in ("peak_mib","working_mib","state_mib"):
            costs_row[name] = max(v[name] for v in rows)
        runs.append(dict(**tag,**score(r),**costs_row,first_moved=rows[0]["moved_fraction"],
                         first_reordered=rows[0]["reordered_fraction"]))
    return runs,cells,checks


def paired(v):
    assert len(v)==6
    mu,s = mean(v),stdev(v)
    hw = t95*s/math.sqrt(6)
    threshold = abs(sum(v))-1.e-10
    flip = sum(abs(sum(a*b for a,b in zip(v,signs)))>=threshold
               for signs in product((-1,1),repeat=6))/64
    return dict(mean=mu,sd=s,lo=mu-hw,hi=mu+hw,flip_p=flip)


def compare(p,runs):
    values = {(r["model"],r["order"],r["seed"],r["rule"]):r for r in runs}
    assert len(values)==len(runs)==120
    averages,pairs,seeds,summaries,decisions = [],[],[],[],[]
    for model in p["models"]:
        for arm in p["controls"]:
            group = [r for r in runs if r["model"]==model and r["rule"]==arm]
            for order in [*p["orders"],"both"]:
                g = [v for v in group if order=="both" or v["order"]==order]
                averages.append(dict(model=model,rule=arm,order=order,n=len(g),
                                     **{k:mean(v[k] for v in g) for k in metrics+costs}))
            if arm=="true":
                continue
            tag = dict(model=model,control=arm)
            cluster = []
            for seed in p["seeds"]:
                sides = []
                for order in p["orders"]:
                    a,b = [values[model,order,seed,c] for c in ("true",arm)]
                    sides.append(dict(**tag,seed=seed,order=order,first_moved=b["first_moved"],
                                      **{k:a[k]-b[k] for k in metrics+costs}))
                pairs.extend(sides)
                cluster.append(dict(**tag,seed=seed,
                                    **{k:mean(r[k] for r in sides) for k in metrics+costs}))
            seeds.extend(cluster)
            summary = {k:paired([r[k] for r in cluster]) for k in metrics}
            summaries.extend(dict(**tag,metric=k,**v) for k,v in summary.items())
            wins = sum(r["end_loss"]<0 for r in cluster)
            effect = wins>=4 and summary["end_loss"]["mean"]<0 and all(
                summary[k]["mean"]>0 for k in ("ap","old")) and all(
                summary[k]["mean"]>=-1. for k in ("learn","last"))
            moved = [r["first_moved"] or 0. for r in group]
            active = sum(m>=.01 for m in moved) if arm in ("trace","sorted") else None
            decisions.append(dict(**tag,primary=arm==p["primary"],D_wins=wins,
                                  AP_wins=sum(r["ap"]>0 for r in cluster),
                                  practical=effect,first_moved_mean=mean(moved) if active is not None else None,
                                  first_above_threshold=active,intervention_sufficient=active>=7 if active is not None else None,
                                  learning_ci_floor=all(summary[k]["lo"]>=-1. for k in ("learn","last")),
                                  D_flip_p=summary["end_loss"]["flip_p"],D_holm=None))
    primary = sorted([d for d in decisions if d["primary"]],key=lambda d:d["D_flip_p"])
    assert len(primary)==2
    previous = 0.
    for j,row in enumerate(primary):
        previous = min(1.,max(previous,(2-j)*row["D_flip_p"]))
        row["D_holm"] = previous
    return averages,pairs,seeds,summaries,decisions


def main():
    p = validate()
    missing = [i for i in range(len(p["jobs"])) if not (out/f"run-{i}.json").is_file()]
    if missing:
        raise SystemExit(f"Missing {len(missing)} runs. First missing rows {missing[:10]}")
    runs,cells,checks = read_all(p)
    averages,pairs,seeds,summaries,decisions = compare(p,runs)
    for name,rows in (("runs",runs),("cells",cells),("checks",checks),("averages",averages),
                      ("pairs",pairs),("seeds",seeds),("summary",summaries)):
        with (out/(name+".csv")).open("w",newline="") as f:
            w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    report = json.dumps(decisions,indent=2,allow_nan=False)
    (out/"decision.json").write_text(report+"\n")
    print(report)


if __name__ == "__main__":
    main()
