"""Complete trajectory evaluation and amplitude ablation for the history inputs."""
import json
from pathlib import Path
from statistics import mean
import sys

here = Path(__file__).resolve().parent
reference = here.parent/"hundred_development_v181"
prior = here.parent/"matrix_exposure_v182"
out = here/"results"
sys.path.insert(0, str(here.parent/"cifar_transfer_v180"))
from metrics import compare, read, save, score

dims = (48, 576, 512, 1024, 2048)
size = 4*sum(v*v for v in dims)
rules = ("pooled", "tight", "length")


def validate(s, method):
    j = s["stage"]
    pooled = method == "pooled"
    bound = .03 / (9 if method == "tight" else 1)
    saved = s["exposure"]
    applied = s["constraints"]
    assert len(applied) == (len(dims) if pooled and j > 1 else 0)
    if j == 10:
        assert not saved and s["optimizer_history"] == 0
    else:
        assert s["optimizer_history"] == size
        assert tuple(z["d"] for z in saved) == dims
        assert [z["rows"] for z in saved] == [4096]*3 + [512]*2
        assert all(z["energy"] > 0 for z in saved)
        if pooled:
            assert all(abs(z["mass"]-j) < 1e-4 for z in saved)
    if j > 1:
        c = s["checks"]
        assert 0 < c["weight_ratio"] <= 1.00001 and c["mean_work"] > 0
    for i, z in enumerate(applied if pooled else saved):
        assert z["d"] == dims[i] and z["price"] >= 0
        assert 0 < z["gain_sq"] <= 1.000001
        assert 0 <= z["after"] <= min(z["before"], bound)+2e-6
        if pooled:
            assert abs(z["total_response"]-bound) <= 3e-6
            assert abs(z["energy"]-(j-1)) <= 1e-4


def trace(raw, method, layers, stages):
    seed = raw["job"][3]
    key = "constraints" if method == "pooled" else "exposure"
    last = [None]*len(dims)
    for s in raw["stages"]:
        validate(s, method)
        c = s["checks"]
        stages.append(dict(method=method, seed=seed, stage=s["stage"], epochs=s["epochs"],
                           selected=s["selected_epoch"], steps=s["steps"],
                           learn=100*s["masked"][-1], weight_ratio=c.get("weight_ratio", 1.),
                           norm=c["mean"]["norm"], cos=c["mean"]["gradient_cos"],
                           time=s["secs"], exit_s=s["exit_s"]))
        for i, z in enumerate(s[key]):
            pooled = method == "pooled"
            lag = s["stage"] - int(pooled)
            row = dict(method=method, seed=seed, after_task=lag, matrix=i, d=z["d"],
                       before=z["before"], after=z["after"], gain_sq=z["gain_sq"],
                       scale=z["price"]/z["energy"] if pooled else z["price"],
                       total_response=z["total_response"] if pooled else "")
            if last[i] is not None:
                assert row["gain_sq"] <= last[i]["gain_sq"]+2e-6
                if pooled:
                    assert row["scale"] >= last[i]["scale"]-1e-3
            last[i] = row
            layers.append(row)


def analyze():
    plan = read(here/"plan.json")
    earlier = read(reference/"plan.json")
    prev = read(prior/"plan.json")
    for k in ("source", "partition", "heldout", "rate", "ap_gain", "tolerance", "target"):
        assert plan[k] == earlier[k] == prev[k]
    assert all(plan[k] == prev[k] for k in ("examples", "patches", "radius"))
    assert plan["rules"] == list(rules)*2 and plan["lifetime"] == 9
    assert plan["jobs"] == [[2, 0, 0, s, 1] for s in (83101, 83102) for _ in rules]
    paths = [out/f"run-{i}.json" for i in range(6)]
    assert all(p.is_file() for p in paths)
    rows = [read(p) for p in paths]
    baselines, controls = [], []
    for i in (0, 2):
        base = read(reference/"results"/f"run-{i}.json")
        control = read(prior/"results"/f"run-{i+1}.json")
        assert base["job"] == earlier["jobs"][i] and base["gpu"] == 4
        assert control["job"] == prev["jobs"][i+1] and control["rule"] == "response"
        baselines.append((i, base, 4))
        controls.append(score(control, prev, i+1, [], 2, "response", 4, "development",
                              lambda s: validate(dict(s, constraints=[]), "response")))
        for r in rows[i//2*3:i//2*3+3]:
            assert r["info"] == control["info"] and r["job"] == control["job"]
            a, b = r["stages"][0], control["stages"][0]
            assert all(a[k] == b[k] for k in ("epochs", "steps", "selected_epoch", "lr", "masked", "all"))
    result, diff, stages, layers = {}, [], [], []
    for idx, method in enumerate(rules):
        pairs = []
        def verify(stage):
            validate(stage, method)
        for n, j in enumerate((idx, idx+3)):
            raw = rows[j]
            assert raw["job"] == plan["jobs"][j] and raw["rule"] == plan["rules"][j]
            trace(raw, method, layers, stages)
            pairs.append((baselines[n], (j, raw, 4)))
            m = score(raw, plan, j, [], 2, method, 4, "development", verify)
            diffs = {k: controls[n][k]-m[k] for k in
                     ("ap","old","learn","last","af","first","steps","elapsed_min")}
            diff.append(dict(seed=m["seed"], subtract=method, **diffs))
        result[method] = compare(here, 2, pairs, "development", method+"-", method, verify)
    assert len(layers) == 270 and len(stages) == 60
    ablate = [d for d in diff if d["subtract"] == "length"]
    checks = dict(both_ap=all(x["ap"] > 1e-8 for x in ablate),
                  both_old=all(x["old"] > 1e-8 for x in ablate),
                  mean_ap=mean(x["ap"] for x in ablate) >= 2-1e-8,
                  learn=mean(x["learn"] for x in ablate) >= -2.5-1e-8,
                  last=mean(x["last"] for x in ablate) >= -2.5-1e-8)
    eligible = [m for m in rules[:2] if result[m]["passed"]]
    if len(eligible) == 2:
        ap = {m: mean(d["ap"] for d in diff if d["subtract"] == m) for m in eligible}
        choice = "pooled" if ap["pooled"] <= ap["tight"]+.5+1e-8 else "tight"
    else:
        choice = eligible[0] if eligible else None
    result.update(selection=choice, direction_checks=checks, direction_supported=all(checks.values()),
                  transfer_bytes=size)
    for name, data in (("layers", layers), ("stages", stages), ("prior-minus-current", diff)):
        save(out, name, data)
    (out/"decision.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print("selection", choice, "direction", checks)


if __name__ == "__main__":
    analyze()
