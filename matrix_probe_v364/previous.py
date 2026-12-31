"""Recompute development scores and paired photo-domain changes from hit counts."""
import csv
import json
from itertools import product
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
STREAM = {"art_painting": (165, 164), "photo": (135, 135),
          "cartoon": (180, 188), "sketch": (300, 313)}
RULES = ("none", "carry01", "carry1", "info01", "info1", "reset1", "fresh1")
SCORES = ("ap", "old", "last", "learn", "end_loss", "worst_old")
PHOTO = ("first", "final", "drop")


def load(version, name, models, rules):
    folder = HERE.parent / name
    config = json.loads((folder / "plan.json").read_text())
    seeds = sorted(config["seeds"])
    assert config["version"] == version and config["split"] == "decision"
    assert len(seeds) == len(set(seeds)) == (6 if version == 358 else 2)
    runs = {}
    for i, (job, rule) in enumerate(zip(config["jobs"], config["rules"], strict=True)):
        if rule not in rules:
            continue
        row = json.loads((folder / "results" / f"run-{i}.json").read_text())
        phase, index, order, seed = job
        model = config["models"][index]
        key = model, order, seed, rule
        assert key not in runs and (row["model"], row["order"], row["seed"], row["rule"]) == key
        assert row["version"] == version and row["job"] == job and phase == 4
        seq = list(STREAM)[::1 if order == 2 else -1]
        assert row["sequence"] == seq and row["split"] == "decision" and len(row["stages"]) == 4
        totals = [STREAM[d][1] for d in seq]
        hits = []
        for j, st in enumerate(row["stages"]):
            assert st["steps"] == STREAM[seq[j]][0] and st["total"] == totals[:j+1]
            assert len(st["hits"]) == j+1 and all(type(v) is int and 0 <= v <= totals[k]
                                                   for k, v in enumerate(st["hits"]))
            hits.append(st["hits"])
        final = [100*n/d for n, d in zip(hits[-1], totals)]
        first = [100*hits[j][j]/totals[j] for j in range(4)]
        p = seq.index("photo")
        r = dict(ap=mean(final), old=mean(final[:-1]), last=final[-1], learn=mean(first),
                 end_loss=mean(first[j]-final[j] for j in range(3)), worst_old=min(final[:-1]),
                 first=first[p], final=final[p], drop=first[p]-final[p], photo_hits=hits[-1][p])
        assert abs(r["ap"] - r["learn"] + .75*r["end_loss"]) < 1e-10
        runs[key] = r
    assert set(runs) == set(product(models, (2, 3), seeds, rules))
    return seeds, runs


def contrast(version, model, order, seeds, runs, candidate, control):
    # The same seed, architecture, split and order must match within each pair.
    a, b = ([runs[model, order, s, rule] for s in seeds] for rule in (candidate, control))
    out = dict(version=version, model=model, order=order, candidate=candidate,
               control=control, seeds=" ".join(map(str, seeds)), photo_total=135)
    for label, data in (("candidate", a), ("control", b)):
        for metric in PHOTO:
            out[f"{label}_{metric}"] = mean(r[metric] for r in data)
    for metric in PHOTO:
        out[f"delta_{metric}"] = mean(x[metric]-y[metric] for x, y in zip(a, b))
    changes = [x["photo_hits"]-y["photo_hits"] for x, y in zip(a, b)]
    out.update(final_hits_delta=" ".join(map(str, changes)), final_wins=sum(x > 0 for x in changes),
               final_ties=changes.count(0), final_losses=sum(x < 0 for x in changes))
    return out


def write(name, rows):
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    with (out / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    models = ("cnn", "transformer")
    seeds, runs = load(358, "matrix_domain_allocation_v358", models, ("none", "endpoint"))
    photo = [contrast(358, m, o, seeds, runs, "endpoint", "none")
             for m, o in product(models, (2, 3))]
    seeds, runs = load(363, "matrix_window_v363", ("transformer",), RULES)
    photo.extend(contrast(363, "transformer", o, seeds, runs, "fresh1", ref)
                 for ref, o in product(("none", "carry01"), (2, 3)))
    previous = []
    for rule in RULES:
        group = [row for key, row in runs.items() if key[-1] == rule]
        previous.append(dict(rule=rule, n=len(group),
                             **{k: mean(r[k] for r in group) for k in SCORES}))
    write("previous.csv", previous)
    write("photo.csv", photo)


if __name__ == "__main__":
    main()
