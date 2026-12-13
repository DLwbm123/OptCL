"""Post-hoc accounting only. Read released development scores without fitting a rule."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
KINDS = ("cnn", "transformer", "language")
EPS = 1e-8


def load(folder, stem):
    with (ROOT / folder / "results" / (stem + ".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def paired(folder, side="both", signal="safe"):
    """Annul the common unrotated score, then average plane repeats within a run."""
    raw = folder.endswith("135")
    by_run = defaultdict(dict)
    for r in load(folder, "trials"):
        if raw:
            if r["eligible"] != "True" or r["side"] != side:
                continue
            if r["signal"] not in (signal, "random"):
                continue
            code = ("random" if r["signal"] == "random" else "target") + r["sign"]
        else:
            code = {"safe": "target1", "reverse": "target-1",
                    "plus": "random1", "minus": "random-1"}.get(r["method"])
            if code is None:
                continue
        run = (r["kind"] if raw else r["setting"], r["arm"], r["order"], r["seed"])
        assert (code, r["rep"]) not in by_run[run]
        by_run[run][code, r["rep"]] = r

    assert len(by_run) == 16
    result = []
    for run, group in by_run.items():
        assert len(group) == 8
        for rep in ("0", "1"):
            if not raw:
                assert len({r["angle"] for (c, j), r in group.items() if j == rep}) == 1
        row = dict(kind=run[0], run=run)
        for field in ("old", "new", "new_nll"):
            def delta(code):
                a = [group[code, j] for j in ("0", "1")]
                return mean(float(r[field]) - (float(r["base_" + field]) if raw else 0)
                            for r in a)
            pos, neg = delta("target1"), delta("target-1")
            row[field + "_odd"] = (pos - neg) / 2
            row[field + "_even"] = (pos + neg) / 2
            row[field + "_random"] = (delta("random1") + delta("random-1")) / 2
        result.append(row)
    return result


def describe(label, rows):
    cols = ("old_odd", "old_even", "new_odd", "new_even", "new_nll_odd",
            "new_nll_even", "new_nll_random")
    print(label, len(rows), *(f"{mean(r[k] for r in rows):+.5f}" for k in cols),
          sum(r["old_odd"] > EPS for r in rows),
          sum(r["new_even"] < -EPS for r in rows),
          sum(r["new_nll_even"] > r["new_nll_random"] + EPS for r in rows))


def gaps(label, rows):
    """Return full change, within change and the reduction of their gap."""
    def avg(k):
        return mean(float(r["delta_" + k]) for r in rows)
    result = []
    for k in ("old", "new"):
        full, inside = avg(k), avg(k + "_inside")
        result += [full, inside, full - inside]
    print(label, len(rows), *(f"{x:+.4f}" for x in result))


if __name__ == "__main__":
    print("version n old_odd old_even new_odd new_even new_nll_odd new_nll_even",
          "random_nll_even old_odd_positive new_even_negative nll_even_above_random")
    for side in ("left", "right", "both"):
        data = paired("transfer_rotation_v135", side, "current")
        describe("135/current/" + side, data)
    describe("135/boundary/both", paired("transfer_rotation_v135", "both", "boundary"))
    for folder in ("transfer_guard_v136", "transfer_margin_v137"):
        values = paired(folder)
        assert {r["run"] for r in values} == {r["run"] for r in data}
        describe(folder, values)
        for kind in KINDS:
            describe(kind, [r for r in values if r["kind"] == kind])

    print("arm n old_full old_within old_gap_closed new_full new_within new_gap_closed")
    history = load("transfer_history_v147", "paired")
    teacher = [r for folder, label in (("transfer_transport_v144", "teacher"),
                                       ("transfer_release_v146", "full"))
               for r in load(folder, "paired") if r["arm"] == label]
    for kind in KINDS:
        block = [r for r in history if r["kind"] == kind]
        for arm in ("history", "scrambled", "radial"):
            gaps(kind + "/" + arm, [r for r in block if r["arm"] == arm])
        gaps(kind + "/teacher", [r for r in teacher if r["kind"] == kind])
        if kind == "language":
            for arm in ("base", "history"):
                q = [r for r in block if r["arm"] == arm]
                print("absolute", arm, *[round(mean(float(r[k]) for r in q), 4)
                                         for k in ("initial", "old_inside", "old", "new")])
