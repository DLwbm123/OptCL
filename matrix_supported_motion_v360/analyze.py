"""Cross-run PACS analysis. Read the earlier run records without changing them."""
import csv
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean
import sys

here = Path(__file__).resolve().parent
out = here / "results"
sys.path.insert(0, str(here.parent))
from matrix_path_response_v359 import analyze as previous

rules = ["selected", "weights", "no_tail"]
controls = ["none", "endpoint", "fixed"]
fields = previous.metrics + previous.costs
comparisons = [
    ("selected", "endpoint", "primary"),
    ("selected", "weights", "mechanism"),
    ("no_tail", "fixed", "mechanism"),
    *((r, "none", "exploratory") for r in rules),
    *((r, "endpoint", "exploratory") for r in rules[1:]),
]


def plans():
    old = json.loads((previous.here / "plan.json").read_text())
    previous.validate_plan(old)
    p = json.loads((here / "plan.json").read_text())
    assert p["version"] == 360 and p["primary"] == "selected" and p["controls"] == rules
    for key in ("source", "phase", "models", "orders", "seeds", "split", "replay_owner",
                "rate", "epochs", "batch_size", "resolution", "tasks", "graph", "parameters",
                "frozen", "development_only", "history_rank", "every", "constant", "strength"):
        assert p[key] == old[key], key
    jobs = [([4, m, o, s], r) for s, o, m, r in product(p["seeds"], p["orders"], range(2), rules)]
    assert list(zip(p["jobs"], p["rules"], strict=True)) == jobs
    return p, old


def check_spectra(record, reference):
    """Only the common prefix should have identical new spectra across trajectories."""
    a = record["stages"][0]["checks"]["fd"]
    errors = []
    for left, right in zip(a, reference, strict=True):
        assert (left["rows"], left["cols"]) == (right["rows"], right["cols"])
        for x, y in zip(left["weights"], right["weights"], strict=True):
            if not math.isclose(x, y, abs_tol=1.e-8, rel_tol=1.e-6):
                raise ValueError(f"First-boundary spectrum mismatch in row {record['row']}")
            errors.append(abs(x-y))
    return max(errors, default=0.)


def audit(record):
    details = []
    for stage in record["stages"]:
        checks = stage["checks"]
        assert len(checks["fd"]) == checks["blocks"]
        if record["rule"] == "no_tail":
            continue
        for j, item in enumerate(checks["fd"]):
            w = item["weights"]
            raw, supported = item["raw_mass"], item["supported_mass"]
            k = min(8, max(1, min(item["rows"], item["cols"])//4))
            assert len(w) == k and all(x >= 0 for x in w)
            assert 0 <= raw <= 1+1.e-5 and 0 <= supported <= 1+1.e-5
            assert abs(sum(w) - supported) < 1.e-8 and supported <= raw+1.e-5
            details.append(dict(row=record["row"], model=record["model"], order=record["order"],
                                seed=record["seed"], rule=record["rule"], stage=stage["stage"],
                                block=j, rows=item["rows"], cols=item["cols"],
                                raw_mass=raw, supported_mass=supported, tail_share=item["tail_share"],
                                left_alignment=item["left_alignment"],
                                right_alignment=item["right_alignment"],
                                weights=json.dumps(w, allow_nan=False)))
    return details


def read_all(plan, old):
    paths = [out / f"run-{i}.json" for i in range(len(plan["jobs"]))]
    missing = [i for i, path in enumerate(paths) if not path.is_file()]
    if missing:
        raise SystemExit(f"Incomplete study. Missing {len(missing)} new rows: {missing}")
    old_runs, _, _ = previous.read_all(old)
    refs = [r for r in old_runs if r["rule"] in controls]
    first = {}
    for row in refs:
        a = json.loads((previous.out / f"run-{row['row']}.json").read_text())
        key = tuple(a["job"])
        s = a["stages"][0]
        if key in first:
            assert s["checks"]["scales"] == first[key]["checks"]["scales"]
        else:
            first[key] = s
    runs, cells, checks, details, spectra, errors = [], [], [], [], {}, []
    for i, path in enumerate(paths):
        a = json.loads(path.read_text())
        key = tuple(plan["jobs"][i])
        try:
            runs.append(previous.read_run(plan, i, a, first[key], cells, checks))
            start = a["stages"][0]["checks"]
            for k in ("scales", "context"):
                assert start[k] == first[key]["checks"][k]
            details.extend(audit(a))
            if a["rule"] == "selected":
                spectra[key] = start["fd"]
            elif a["rule"] == "weights":
                errors.append(check_spectra(a, spectra[key]))
        except (AssertionError, ValueError, TypeError, KeyError) as ex:
            raise ValueError(f"Invalid new row {i}: {ex}") from ex
    assert len(errors) == 4 and len({r["device"] for r in runs + refs}) == 1
    assert len(cells) == 120 and len(checks) == 48 and sum(r["steps"] for r in checks) == 9360
    for row in runs + refs:
        row["version"] = plan["version"] if row["rule"] in rules else old["version"]
    return runs + refs, cells, checks, details, max(errors)


def compare(p, runs, error):
    index = {(r["model"], r["order"], r["rule"]):r for r in runs}
    assert len(index) == len(runs) == 24
    averages, pairs, summary = [], [], []
    for model in p["models"]:
        for rule in rules + controls:
            for order in [*p["orders"], "both"]:
                group = [index[model, o, rule] for o in p["orders"] if order in (o, "both")]
                averages.append(dict(model=model, rule=rule, version=group[0]["version"],
                                     order=order, n_orders=len(group),
                                     **{k:mean(r[k] for r in group) for k in fields}))
        for arm, control, role in comparisons:
            tag = dict(model=model, candidate=arm, control=control, role=role)
            group = []
            for order in p["orders"]:
                a, b = index[model, order, arm], index[model, order, control]
                group.append(dict(**tag, seed=a["seed"], order=order,
                                  candidate_version=a["version"], candidate_row=a["row"],
                                  control_version=b["version"], control_row=b["row"],
                                  **{k:a[k]-b[k] for k in fields}))
            pairs.extend(group)
            summary.append(dict(**tag, n_orders=len(group),
                                **{k:mean(row[k] for row in group) for k in fields}))

    def gate(control):
        result = {}
        for row in summary:
            if row["candidate"] != "selected" or row["control"] != control:
                continue
            # Guard only against numerical ties in percentages computed from counts.
            tests = dict(old_higher=row["old"] > 1.e-10, last_not_lower=row["last"] >= -1.e-10)
            if control == "endpoint":
                tests["learn_within_one"] = row["learn"] >= -1.-1.e-10
            result[row["model"]] = dict(delta={k:row[k] for k in previous.metrics},
                                        gates=tests, practical=all(tests.values()))
        assert set(result) == set(p["models"])
        return dict(control=control, by_model=result, both_pass=all(v["practical"] for v in result.values()))

    main, direction = gate("endpoint"), gate("weights")
    verdict = dict(primary="selected", control="endpoint", development_only=True,
                   seeds=p["seeds"], orders=p["orders"], n_runs=12, reference_runs=12,
                   total_steps=9360, device=runs[0]["device"], first_max_spectrum_error=error,
                   primary_comparison=main, direction_comparison=direction,
                   primary_pass=main["both_pass"],
                   direction_signal=main["both_pass"] and direction["both_pass"])
    return averages, pairs, summary, verdict


def main():
    p, old = plans()
    runs, cells, checks, details, error = read_all(p, old)
    averages, pairs, summary, verdict = compare(p, runs, error)
    report = json.dumps(verdict, indent=2, allow_nan=False) + "\n"
    # All per-stage diagnostics are from this study. runs and averages include
    # the three paired controls identified by their earlier version and row.
    for name, data in (("runs", runs), ("cells", cells), ("checks", checks),
                       ("spectra", details), ("averages", averages), ("pairs", pairs),
                       ("summary", summary)):
        tmp = out / f"{name}.csv.part"
        with tmp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
        tmp.replace(out / f"{name}.csv")
    tmp = out / "decision.json.part"
    tmp.write_text(report)
    tmp.replace(out / "decision.json")
    print("Primary screen passed:", verdict["primary_pass"])
    print("Independent direction signal:", verdict["direction_signal"])


if __name__ == "__main__":
    main()
