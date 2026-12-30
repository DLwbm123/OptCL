"""Audit the paired native trajectories. Metrics are in percentage points."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

from study import HERE, specification, read, differences

out = HERE/"results"


def write(name, rows):
    with (out/name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k:round(v,8) if isinstance(v,float) else v for k,v in row.items()})


def evaluate(row, switches, cells):
    plan, previous, params = specification(row)
    data = read(out/f"run-{row}.json")
    assert data["device"] == 2 and data["row"] == row and data["phase"] == 357
    assert data["penalty_on"] == (row >= 6) and data["parameters"] == params
    assert data["parent_version"] == previous["phase"]
    assert all(data[k]==previous[k] for k in ("order","seed","sequence","model","split","rule"))
    assert len(data["stages"]) == 10 and data["elapsed"] > 0
    assert not (out/f"pair-mismatch-{row}.json").exists()
    first = data["stages"][0]
    assert data["first_match"] == (not differences(first,previous["stages"][0]))
    if row >= 6:
        pair = read(out/f"run-{row-6}.json")
        assert data["pair_first_match"] and not differences(first,pair["stages"][0])
        assert data["parameters"] == dict(pair["parameters"],penalty=128)
    tag = dict(row=row, model=data["model"], reference=data["rule"], penalty=params["penalty"])
    a, changes = {}, []
    old_deltas, losses = [], []
    for t,(s, archived) in enumerate(zip(data["stages"],previous["stages"],strict=True),1):
        assert s["stage"] == t and s["steps"] == 540 and s["frozen"] == 10*(t-1)
        assert s["total"] == [500]*t
        for field in ("hits","groups","within"):
            assert len(s[field]) == t
        for field in ("old_only_hits","old_to_new_loss"):
            assert len(s[field]) == t-1
        c = s["checks"]
        assert c["min_steps"] == c["steps"] == s["steps"]
        assert c["totals"]["count"] == c["blocks"]*s["steps"]
        assert all(math.isfinite(x) for x in c["totals"].values())
        if row >= 6 and any(s[k] != archived[k] for k in ("hits","within","groups")):
            changes.append(t)
        for j,(h,w,g) in enumerate(zip(s["hits"],s["within"],s["groups"],strict=True),1):
            assert len(g)==t and 0<=h<=g[j-1]<=sum(g)==500 and h<=w<=500
            a[t,j] = h/5.
            old = lost = None
            if j<t:
                old, lost = s["old_only_hits"][j-1], s["old_to_new_loss"][j-1]
                assert h<=old<=w and old-h==lost and 0<=lost<=g[-1]
                if t==2:
                    assert old==w
            cells.append(dict(**tag,stage=t,group=j,n=500,hits=h,within=w,
                              masked_hits=old,new_competition=lost))
        if t>1:
            before = mean(a[t-1,j] for j in range(1,t))
            masked = mean(s["old_only_hits"])/5.
            after = mean(a[t,j] for j in range(1,t))
            internal = before-masked
            lost = mean(s["old_to_new_loss"])/5.
            assert abs(before-after-internal-lost) < 1e-8
            old_deltas.append(internal)
            losses.append(lost)
            switches.append(dict(**tag,stage=t,old_before=before,old_masked=masked,old_joint=after,
                                 old_internal_drop=internal,competition=lost,net_drop=before-after,
                                 new_joint=a[t,t]))
    acq = mean(a[j,j] for j in range(1,11))
    ap = mean(a[10,j] for j in range(1,11))
    old = mean(a[10,j] for j in range(1,10))
    decline = mean(a[j,j]-a[10,j] for j in range(1,10))
    assert abs(acq-.9*decline-ap) < 1e-8
    # Each of the nine old groups acquires one additional term per later switch.
    # This telescoping identity is a descriptive decomposition, not a selection metric.
    within_drop = sum(k*x/9 for k,x in enumerate(old_deltas,1))
    new_competition = sum(k*x/9 for k,x in enumerate(losses,1))
    assert abs(within_drop+new_competition-decline) < 1e-8
    return dict(**tag,ap=ap,old=old,net_drop=decline,learn=acq,last=a[10,10],
                worst_old=min(a[10,j] for j in range(1,10)),
                af=mean(max(a[t,j] for t in range(j,11))-a[10,j] for j in range(1,10)),
                switch_internal=mean(old_deltas),switch_competition=mean(losses),
                cumulative_internal=within_drop,cumulative_competition=new_competition,
                seconds=data["elapsed"],peak_bytes=max(s["peak"] for s in data["stages"]),
                history_bytes=max(s["state"] for s in data["stages"]),
                first_match=data["first_match"],
                different_archived_stages=" ".join(map(str,changes)) if row>=6 else "NA")


def main():
    switches, cells = [], []
    scores = [evaluate(i,switches,cells) for i in range(12)]
    cols = ("ap","old","net_drop","learn","last","worst_old","af","switch_internal",
            "switch_competition","cumulative_internal","cumulative_competition")
    def delta(a,b):
        assert scores[a]["model"] == scores[b]["model"]
        return {k:scores[a][k]-scores[b][k] for k in cols}

    paired, extra = [], []
    for j in (4,5,0,1,2,3):
        d = delta(j+6,j)
        support = (d["ap"]>0 and d["old"]>0 and d["net_drop"]<0
                   and min(d["learn"],d["last"]) >= -2.5)
        paired.append(dict(model=scores[j]["model"],reference=scores[j]["reference"],
                           enabled=j+6,disabled=j,**d,practical=support))
    for m in (0,1):
        for shift,label in ((2,"add_reference"),(4,"modulate_reference")):
            j = m + shift
            enhanced, base = delta(j+6,j+4), delta(j,j-2)
            for k,v in (("on",enhanced),("off",base),
                        ("interaction",{k:enhanced[k]-base[k] for k in cols})):
                extra.append(dict(model=scores[m]["model"],effect=label,penalty=k,**v))
    assert len(switches)==108 and len(cells)==660
    for name,rows in (("scores",scores),("paired",paired),("interaction",extra),
                      ("switches",switches),("cells",cells)):
        write(name+".csv",rows)
    print(json.dumps(paired,indent=2))


if __name__=="__main__":
    main()
