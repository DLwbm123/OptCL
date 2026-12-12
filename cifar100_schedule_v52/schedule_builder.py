from pathlib import Path
import json
from statistics import mean


def learn():
    root = Path(__file__).resolve().parent
    record = json.loads((root.parent/"cifar100_secant_v40/results/316100-memory.json").read_text())
    assert record["seed"]==316100 and record["arm"]=="memory"
    weights = [[c["a"] for c in t["checks"]] for t in record["stages"]]
    assert len(weights)==10 and all(len(a)==15 for a in weights)
    later = [[mean(t[e][j] for t in weights[1:]) for j in range(3)] for e in range(15)]
    return [weights[0],later]


if __name__=="__main__":
    Path(__file__).with_name("schedule.json").write_text(json.dumps(learn(),indent=2)+"\n")
