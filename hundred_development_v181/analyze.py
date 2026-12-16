"""Score a benchmark only after both pairs from that benchmark are complete."""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/"cifar_transfer_v180"))
from metrics import compare, read


def analyze(bench=None):
    if bench is None:
        return [analyze(i) for i in (2, 3)]
    assert bench in (2, 3)
    plan = read(here/"plan.json")
    ids = [i for i, job in enumerate(plan["jobs"]) if job[0] == bench]
    assert len(ids) == 4
    paths = {i: here/"results"/f"run-{i}.json" for i in ids}
    assert all(p.is_file() for p in paths.values())
    runs = {i: read(p) for i, p in paths.items()}
    assert all(x["job"] == plan["jobs"][i] for i, x in runs.items())
    pairs = [[(i, runs[i], plan["devices"][i]) for i in ids[offset:offset+2]] for offset in (0, 2)]
    prefix = "task-" if bench == 2 else "class-"
    return compare(here, bench, pairs, "development", prefix)


if __name__ == "__main__":
    analyze()
