"""Exact counts for the two development partitions, independent of the latest run."""
from csv import DictWriter
from decimal import Decimal
import json
from pathlib import Path
from statistics import mean

here = Path(__file__).resolve().parent
out = here / "results"
splits = [
    ("first", (73101, 73102), "matrix_retention_v171", "matrix_velocity_v175"),
    ("second", (73621, 73622), "matrix_scale_v176", "matrix_scale_v176"),
]


def grid(source, seed, method):
    root = here.parent/source
    plan = json.loads((root/"plan.json").read_text())
    i = plan["jobs"].index([seed, method])
    v = json.loads((root/"results"/f"run-{i}.json").read_text())
    assert v["rule"] == method and v["job"][3] == seed
    assert v["info"]["sequence"] == [[2*j, 2*j+1] for j in range(5)]
    assert v["info"]["tests"] == [1000]*5
    result = {}
    for t, s in enumerate(v["stages"], 1):
        assert t == s["stage"] and t == len(s["grid"])
        for j, b in enumerate(s["grid"], 1):
            assert b["task"] == j and b["n"] == 1000
            assert b["within"] - b["hits"] == sum(b["lost_to"]) == b["cross"]
            result[t, j] = dict(accuracy=b["hits"], within=b["within"], cross=b["cross"],
                                **{f"lost_{i}": n for i, n in enumerate(b["lost_to"], 1)})
    return result


def save(name, rows):
    with (out/(name+".csv")).open("w", newline="") as f:
        writer = DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def analyze():
    all_rows, by_split = [], []
    for name, seeds, r, m in splits:
        ref = [grid(r, seed, "reference") for seed in seeds]
        candidate = [grid(m, seed, "rms") for seed in seeds]
        parts = []
        ends = []
        current = []
        for j in range(1, 6):
            for role, t in [("learn", j), ("end", 5)]:
                values = {}
                for key in ("reference", "rms"):
                    runs = ref if key == "reference" else candidate
                    values[key] = {f: Decimal(sum(x[t, j][f] for x in runs))/20 for f in runs[0][t, j]}
                delta = {f: v-values["reference"][f] for f, v in values["rms"].items()}
                assert delta["accuracy"] == delta["within"] - delta["cross"]
                all_rows.append(dict(split=name, task=j, time=role,
                                     reference=values["reference"]["accuracy"], rms=values["rms"]["accuracy"],
                                     **{"delta_"+f: v for f, v in delta.items()}))
                (parts if role == "learn" else ends).append(delta)
                if role == "end":
                    current.append(values["rms"]["accuracy"])
        assert all(z["accuracy"] < 0 for z in parts)
        target_last = current[-1] - ends[-1]["accuracy"] - 1
        target_gain = Decimal(2)
        ref_ap = mean(current) - mean(z["accuracy"] for z in ends)
        required_old = (5*(ref_ap+target_gain)-target_last)/4
        deficit = -mean(z["accuracy"] for z in parts)
        delta_ap = mean(z["accuracy"] for z in ends)
        by_split.append(dict(split=name, ap=delta_ap, old=mean(z["accuracy"] for z in ends[:-1]),
                             learn=-deficit, last=ends[-1]["accuracy"],
                             share_groups_2_3_pct=round(-100*sum(z["accuracy"] for z in parts[1:3])/(5*deficit), 4),
                             learn_within=mean(z["within"] for z in parts),
                             learn_cross=mean(z["cross"] for z in parts),
                             improve_learn_to_tolerance=deficit-1, target_last=target_last,
                             improve_last_to_tolerance=target_last-current[-1],
                             required_old_if_at_last_tolerance=required_old,
                             old_margin_if_at_last_tolerance=mean(current[:-1])-required_old))
    save("groups", all_rows)
    save("headroom", by_split)


if __name__ == "__main__":
    analyze()
