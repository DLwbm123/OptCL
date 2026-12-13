"""Paired descriptive analysis, independent of training and optimizer selection."""
import csv
from pathlib import Path
import json
import math
from statistics import mean, median

folder = Path(__file__).resolve().parent
out = folder/"results"
cfg = json.loads((folder/"lock.json").read_text())
gate = cfg["gate"]
eps = gate["eps"]


def save(name, rows):
    with (out/(name+".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def values(score):
    a, b = score["old"], score["new"]
    assert a["n"] == b["n"] and a["n"] in (300, 500)
    def frac(t, key):
        return t[key]*100/t["n"]
    return dict(old=frac(a,"correct"), new=frac(b,"correct"), old_ce=a["ce"], new_ce=b["ce"],
                old_inside=frac(a,"within"), new_inside=frac(b,"within"),
                old_restricted=frac(a,"restricted"), old_other=frac(a,"other"),
                new_other=frac(b,"other"))


def measure(before, obs):
    p, m = values(obs["plus"]), values(obs["minus"])
    row = {}
    for k in before:
        row["delta_"+k] = p[k]-before[k]
        row["odd_"+k] = (p[k]-m[k])/2
        row["even_"+k] = (p[k]+m[k])/2 - before[k]
    row["delta_avg"] = (row["delta_old"]+row["delta_new"])/2
    row.update(("cos_"+k, v) for k,v in obs["slopes"].items())
    assert all(math.isfinite(v) for v in row.values())
    assert all(abs(v)<=1.+eps for v in obs["slopes"].values())
    return row


def collect():
    rows, controls, base, resources = [], [], [], []
    assert len(list(out.glob("pair-??.json"))) == 9
    for i in range(1,10):
        p = json.loads((out/f"pair-{i:02d}.json").read_text())
        assert p["i"] == i and p["split"] == "development" and p["kind"] == cfg["settings"][(i-1)%3]
        assert [p["order"],p["seed"]] == cfg["pairs"][(i-1)//3]
        assert len(p["states"]) == 3
        tag = {k:p[k] for k in ("i","kind","order","seed")}
        resources.append(dict(**tag,seconds=p["seconds"],peak_mib=p["peak_mib"]))
        for third, item in enumerate(p["states"],1):
            info, data = item["info"], item["measurements"]
            j = item["index"]
            assert j == third*p["steps"]//3 and item["replayed"] and list(data) == cfg["arms"]
            header = dict(**tag, third=third, step=j)
            before = values(item["base"])
            facts = info["actions"]
            assert set(facts) == set(cfg["arms"])
            def discrepancy(keys):
                lengths = [facts[k][w] for k in keys for w in ("plus","minus")]
                return max(lengths)/min(lengths)-1
            small = discrepancy(("step","matched"))
            large = discrepancy(("full","mass","shape","random"))
            base.append(dict(**header, **before, small_error=small, common_error=large,
                             **{k:v for k,v in info.items() if k!="actions"}))
            for k in cfg["arms"]:
                controls.append(dict(**header, arm=k, **facts[k]))
                result = measure(before, data[k])
                rows.append(dict(**header, arm=k, **result))
    return rows, controls, base, resources


def collapse(rows, keys, cols):
    blocks = {}
    for r in rows:
        tag = tuple(r[k] for k in keys)
        blocks.setdefault(tag, []).append(r)
    return [dict(**dict(zip(keys,tag)), **{k:mean(r[k] for r in sub) for k in cols}) for tag,sub in blocks.items()]


def analyze():
    raw, controls, base, resources = collect()
    cols = list(raw[0])[7:]
    assert "cos_old" in cols and "delta_old" in cols
    paired = collapse(raw, ("i","kind","order","seed","arm"), cols)
    assert len(raw) == 189 and len(paired) == 63
    summary, times = [], []
    for kind in ["all"] + cfg["settings"]:
        def use(r):
            return kind in ("all",r["kind"])
        streams = [r for r in paired if use(r)]
        points = [r for r in raw if use(r)]
        for x in collapse(streams, ("arm",), cols):
            sub = [r for r in streams if r["arm"] == x["arm"]]
            worst = min(r["delta_new"] for r in points if r["arm"]==x["arm"])
            summary.append(dict(kind=kind, **x, worst=worst,
                     wins=sum(r["delta_old"]>eps for r in sub),
                     pos_cos=sum(r["cos_old"]>eps for r in sub),
                     pos_odd=sum(r["odd_old"]>eps for r in sub)))
        for x in collapse(points, ("third","arm"), cols):
            times.append(dict(kind=kind, **x))
    table = {(r["i"],r["arm"]):r for r in paired}
    main = {r["arm"]:r for r in summary if r["kind"]=="all"}
    def every_model(arm,col):
        return all(r[col] > eps for r in summary if r["kind"]!="all" and r["arm"]==arm)
    def gap(a, b, k):
        v = [table[i,a][k]-table[i,b][k] for i in range(1,10)]
        return dict(mean=mean(v), wins=sum(x>eps for x in v))
    diff = gap("cumulative","step","cos_old")
    amp = gap("cumulative","matched","odd_old")
    comp = gap("mass","shape","odd_old")
    within = gap("mass","shape","odd_old_inside")
    match = max(max(r["small_error"],r["common_error"]) for r in base)
    ok = match <= gate["matching"]
    n = gate["positive"]
    shape = main["shape"]
    d = dict(match_error=match, matching=ok, streams=9, checkpoints=27,
             ratio_median=median(r["natural_ratio"] for r in base),
             cosine_difference=diff, scale_difference=amp, mass_difference=comp, inside_difference=within,
             unit_signal=diff["mean"]>eps and diff["wins"]>=n and every_model("cumulative","cos_old")
                 and main["cumulative"]["cos_old"] > main["random"]["cos_old"]+eps,
             magnitude=ok and amp["mean"]>=gate["odd"]-eps and amp["wins"]>=n,
             mass_dominates=ok and comp["mean"]>=gate["odd"]-eps and comp["wins"]>=n
                 and comp["mean"]>within["mean"]+eps,
             advance_shape=ok and shape["delta_old"]>=gate["odd"]-eps and shape["wins"]>=n
                 and every_model("shape","delta_old") and shape["worst"]>=gate["new"]-eps
                 and all(shape["delta_avg"]>main[b]["delta_avg"]+eps for b in ("full","random")))
    for stem, rows in (("positions",raw), ("controls",controls), ("base",base), ("resources",resources),
                       ("paired",paired), ("summary",summary), ("timing",times)):
        save(stem, rows)
    (out/"decision.json").write_text(json.dumps(d,indent=2)+"\n")
    print(d)


if __name__ == "__main__":
    analyze()
