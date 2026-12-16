"""Decompose final performance without changing the primary evaluation."""
from pathlib import Path
from statistics import mean
import csv
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"cifar_transfer_v180"))
from metrics import save


def phases(grid):
    n = max(t for t,j in grid)
    assert len(grid) == n*(n+1)//2
    learn = mean(grid[j,j] for j in range(1,n+1))
    ap = mean(grid[n,j] for j in range(1,n+1))
    change = mean(grid[j+1,j]-grid[j,j] for j in range(1,n))
    later = mean(grid[n,j]-grid[j+1,j] for j in range(1,n))
    first = mean(grid[n,j] for j in range(1,n//2+1))
    first_half = mean(grid[n//2,j] for j in range(1,n//2+1))
    assert abs(ap-learn-(n-1)/n*(change+later)) < 1.e-6
    return dict(ap=ap, learn=learn, first_switch=change, later=later,
                initial_half=first_half, retained_half=first,
                old_after_one=mean(grid[j+1,j] for j in range(1,n)),
                net=ap-learn)


def rows(path, role):
    with path.open() as f:
        data = [r for r in csv.DictReader(f) if r["role"] == role]
    seeds = sorted(set(r["seed"] for r in data))
    assert len(seeds)>=2
    result = []
    for s in seeds:
        grid = {(int(r["stage"]),int(r["task"])):float(r["accuracy"]) for r in data if r["seed"] == s}
        result.append(dict(role=role,seed=s,**phases(grid)))
    result.append(dict(role=role,seed="mean",**{k:mean(r[k] for r in result) for k in phases(grid)}))
    return result


if __name__ == "__main__":
    out = here/"results"
    prior = here.parent/"hundred_development_v181"/"results"/"class-cells.csv"
    total = rows(prior,"FOGO")+rows(prior,"rms")
    for label in ("channel","direction"):
        total.extend(rows(out/(label+"-cells.csv"),label))
    save(out,"switch",total)
    from plot import draw
    draw(out,"CIFAR-100   类增量重建   ·   ResNet-18 与 DER++","通道响应","channel-")
