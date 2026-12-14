"""Validate complete pairs, then write all endpoints and predefined decisions.

Run with the experiment directory as the working directory. Python stdlib only.
"""
from pathlib import Path
import csv
from statistics import mean, stdev
import json
import math

out = Path("results")
cfg = json.loads(Path("lock.json").read_text())
names = cfg["arms"] + ["muon"]
keys = ("order", "seed", "classes", "split")
metrics = ["t1","old","new","avg","af","old_in","new_in","old_lost","new_lost",
           "old_cross","new_cross","old_loss","new_loss","auroc","center","separation",
           "old_gap","new_gap","old_ties","new_ties","ms","mean_ms","seconds","t1_seconds","mib"]


def write(name, rows):
    with (out/name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def load_pairs():
    assert cfg["frozen"] and len({e for e,s in cfg["pairs"]}) == len(cfg["pairs"])
    assert {p.name for p in out.glob("pair-*.json")} == {f"pair-{i}.json" for i,s in cfg["pairs"]}
    data = []
    for order, seed in cfg["pairs"]:
        f = f"pair-{order}.json"
        x = json.loads((out/f).read_text())
        assert (x["order"],x["seed"],x["split"]) == (order,seed,"development")
        assert len(x["classes"]) == 2 and len(set(sum(x["classes"], []))) == 20
        assert list(x["arms"]) == cfg["arms"] and list(x["external"]) == cfg["external"]
        assert x["first"]["steps"] == cfg["steps"][0] and x["moment"]["count"] == 96
        for value in x["arms"].values():
            assert value["steps"] == cfg["steps"][1] and len(value["score"]) == 2
            assert value["diagnostics"]["persistent"]["count"] == 20*value["steps"]
            assert value["diagnostics"]["fresh"]["count"] == value["steps"]
            if value.get("initial") == "mode":
                assert x["alternative"]["steps"] == cfg["steps"][0]
                assert x["alternative_moment"]["count"] == 96
        if "muon" not in x["external"]:
            source = json.loads((Path("..")/cfg["compare"]/"results"/f).read_text())
            assert all(x[k] == source[k] for k in keys)
            x["external"]["muon"] = source["external"]["muon"]
        assert [v["steps"] for v in x["external"]["muon"]] == cfg["steps"]
        data.append(x)
    return data


def make_row(x, name):
    if name in x["external"]:
        first, second = x["external"][name]
    else:
        first, second = x["first"], x["arms"][name]
        if second.get("initial") == "mode":
            first = x["alternative"]
    a = first["score"][0]["seen"]
    (o,n) = second["score"]
    assert all(0 <= z["seen"] <= z["within"] <= 100 and
               z["within"]-z["seen"] <= z["cross"]+1e-7 for z in (o,n))
    common = dict(order=x["order"], seed=x["seed"], arm=name)
    raw = dict(t1=a, old=o["seen"], new=n["seen"], avg=(o["seen"]+n["seen"])/2,
               af=a-o["seen"], old_in=o["within"], new_in=n["within"],
               old_lost=o["within"]-o["seen"], new_lost=n["within"]-n["seen"],
               old_cross=o["cross"], new_cross=n["cross"], old_loss=o["loss"],
               new_loss=n["loss"], ms=second["ms"], mean_ms=second["mean_ms"],
               seconds=second["seconds"], t1_seconds=first["seconds"], mib=second["peak_mib"])
    raw.update(second.get("competition", {}))
    assert all(math.isfinite(v) for v in raw.values())
    return {**common, **{k:round(raw[k],9) if k in raw else None for k in metrics}}


def delta(a, b):
    assert a["order"] == b["order"] and a["seed"] == b["seed"]
    row = dict(order=a["order"],seed=a["seed"],arm=a["arm"],ref=b["arm"])
    for k in metrics:
        row[k] = round(a[k]-b[k],9) if None not in (a[k], b[k]) else None
    return row


def summarize(rows, meta, paired=False):
    r = dict(**meta, n=len(rows))
    for k in metrics:
        values = [z[k] for z in rows]
        if None in values:
            assert all(z is None for z in values)
            values = []
        r[k] = round(mean(values),9) if values else None
        r[k+"_sd"] = round(stdev(values),9) if values else None
        if paired:
            r[k+"_wins"] = sum(v > 0 for v in values) if values else None
            r[k+"_losses"] = sum(v < 0 for v in values) if values else None
            r[k+"_loo_min"] = round((sum(values)-max(values))/(len(values)-1),9) if values else None
            r[k+"_loo_max"] = round((sum(values)-min(values))/(len(values)-1),9) if values else None
    return r


def evaluate(d, g, field):
    return dict(old_ok=d["old"] >= g["old"], new_ok=d["new"] >= g["new"],
                avg_ok=d["avg"] > g["avg"], majority=d[field+"_wins"] >= g["win"])


def main():
    records = load_pairs()
    print("validated", len(records), "complete pairs")
    if cfg.get("check_original", cfg["study"].startswith("Paired development")):
        for x in records:
            orig = json.loads((Path("..")/"transfer_matrix_v165"/"results"/f"pair-{x['order']}.json").read_text())
            assert all(x[k] == orig[k] for k in keys)
            assert orig["first"]["score"] == x["first"]["score"]
            assert orig["arms"]["joint"]["score"] == x["arms"]["joint"]["score"]
        print("matched prior endpoint counts and CE")
    table = {name:[make_row(x,name) for x in records] for name in names}
    write("streams.csv", [z for bundle in zip(*table.values()) for z in bundle])
    write("summary.csv", [summarize(rows, dict(arm=name)) for name, rows in table.items()])
    raw = [dict(order=x["order"], arm=name, block=k, **values)
           for x in records for name,v in x["arms"].items() for k,values in v["diagnostics"].items()]
    write("diagnostics.csv", raw)
    pairs = [(a,b) for a in names if a != "muon" for b in ["joint","muon"] if a != b]
    primary = cfg["primary"]
    pairs.extend((primary,b) for b in names if b not in [primary, "joint", "muon"])
    contrasts, effects = {}, []
    for a,b in pairs:
        diffs = [delta(x,y) for x,y in zip(table[a],table[b])]
        effects.extend(diffs)
        contrasts[a,b] = summarize(diffs,dict(arm=a,ref=b),paired=True)
    write("effects.csv", effects)
    write("contrasts.csv", list(contrasts.values()))
    m = contrasts[primary,"muon"]
    j = contrasts[primary,"joint"]
    gm = evaluate(m,cfg["gate"],"old")
    gj = evaluate(j,cfg["gate_new"],"new")
    answer = dict(primary=primary,n=len(records),muon=gm,joint=gj,
                  original_gate=all(gm.values()),recovery_gate=all(gj.values()),
                  less_forgetting=m["af"] < 0,smaller_new_deficit=m["new"] > contrasts["joint","muon"]["new"],
                  joint_decision=all(gm.values()) and all(gj.values()) and m["af"] < 0)
    (out/"decision.json").write_text(json.dumps(answer,indent=2)+"\n")
    print(answer)


if __name__ == "__main__":
    main()
