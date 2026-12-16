"""Full rerun against the five archived public same-seed reference streams."""
from pathlib import Path
from metrics import compare, read

here = Path(__file__).resolve().parent
baseline = here.parent/"visual_benchmark_v170"


def analyze():
    plan = read(here/"plan.json")
    old_plan = read(baseline/"plan.json")
    assert plan["source"] == old_plan["source"]
    assert plan["jobs"] == [[1, 3, 0, s, 1] for s in range(1, 6)]
    assert plan["baseline"] == [2, 52, 54, 56, 58]
    pairs = []
    for j, i in enumerate(plan["baseline"]):
        ref = read(baseline/"results"/f"run-{i}.json")
        assert ref["job"] == old_plan["jobs"][i]
        assert old_plan["devices"][i] == plan["original_devices"][j]
        x = read(here/"results"/f"run-{j}.json")
        pairs.append(((i, ref, old_plan["devices"][i]), (j, x, plan["devices"][j])))
    return compare(here, 1, pairs, "formal")


if __name__ == "__main__":
    analyze()
