"""Compare the two prespecified policies with both complete controls."""
from pathlib import Path
from statistics import mean
import json
import sys

here = Path(__file__).resolve().parent
prev = here.parent/"hundred_development_v181"
out = here/"results"
sys.path.insert(0, str(here.parent/"cifar_transfer_v180"))
from metrics import compare, read, save, score

dims = (48, 576, 512, 1024, 2048)
size = 4*sum(v*v for v in dims)


def verify(stage):
    item = stage["exposure"]
    if stage["stage"] == 10:
        assert not item and stage["optimizer_history"] == 0
    else:
        assert stage["optimizer_history"] == size
        assert tuple(v["d"] for v in item) == dims
        assert [z["rows"] for z in item] == [4096]*3+[512]*2
        for z in item:
            assert z["price"] >= 0 and 0 <= z["after"] <= min(z["before"], .03)+2e-6
            assert 0 < z["gain_sq"] <= 1.000001
    if stage["stage"] > 1:
        assert 0 < stage["checks"]["weight_ratio"] < 1.00001


def analyze():
    plan = read(here/"plan.json")
    earlier = read(prev/"plan.json")
    assert all(plan[k] == earlier[k] for k in ("source", "partition", "heldout", "rate", "tolerance", "ap_gain"))
    assert plan["rules"] == ["matched", "response"]*2
    assert plan["jobs"] == [[2, 0, 0, s, 1] for s in (83101, 83102) for _ in range(2)]
    assert all((p/"results"/f"run-{i}.json").is_file() for p in (here, prev) for i in range(4))
    prev_rows = [read(prev/"results"/f"run-{i}.json") for i in range(4)]
    for i, r in enumerate(prev_rows):
        assert r["job"] == earlier["jobs"][i] and r["gpu"] == earlier["devices"][i] == 4
    baselines = {i: score(prev_rows[i], earlier, i, [], 2, "rms", 4, "development") for i in (1, 3)}
    rows = [read(out/f"run-{i}.json") for i in range(4)]
    comparisons, layers, progress, result = [], [], [], {}
    for offset, method in enumerate(("matched", "response")):
        pairs = []
        for i in (0, 2):
            v = i + offset
            raw = rows[v]
            seed = raw["job"][3]
            before = prev_rows[i+1]
            assert raw["info"] == before["info"] and raw["job"] == before["job"]
            assert raw["rule"] == plan["rules"][v] and raw["gpu"] == 4
            if method == "response":
                a, b = raw["stages"][0], before["stages"][0]
                assert all(a[k] == b[k] for k in ("epochs", "steps", "selected_epoch", "lr", "all", "masked"))
                for s in raw["stages"]:
                    verify(s)
                    layers.extend(dict(seed=seed, stage=s["stage"], **z) for z in s["exposure"])
                for j in range(5):
                    line = [s["exposure"][j]["gain_sq"] for s in raw["stages"][:-1]]
                    assert all(b <= a+2e-6 for a,b in zip(line, line[1:]))
            else:
                assert all(s["optimizer_history"] == 0 and not s["exposure"] for s in raw["stages"])
            for s in raw["stages"]:
                c = s["checks"]
                progress.append(dict(seed=seed, method=method, stage=s["stage"], norm=c["mean"]["norm"],
                                     cos=c["mean"]["gradient_cos"], weight_ratio=c.get("weight_ratio", 1.),
                                     learn=s["masked"][-1]*100, epochs=s["epochs"], best=s["selected_epoch"],
                                     steps=s["steps"], time=s["secs"], exit_s=s["exit_s"]))
            metrics = score(raw, plan, v, [], 2, method, 4, "development", verify if method == "response" else None)
            comparisons.append(dict(seed=seed, method=method, **{k: metrics[k]-baselines[i+1][k] for k in
                                    ("ap","old","af","learn","last","end_af","steps","elapsed_min")}))
            pairs.append(((i,prev_rows[i],4), (v,raw,4)))
        result[method] = compare(here, 2, pairs, "development", method+"-", method,
                                 verify if method == "response" else None)
    assert len(layers) == 90 and len(progress) == 40
    diff = [x for x in comparisons if x["method"] == "response"]
    check = dict(ap_each=all(r["ap"] > 1e-8 for r in diff), mean_ap=mean(r["ap"] for r in diff) >= 2-1e-8,
                 learn=mean(r["learn"] for r in diff) >= -2.5-1e-8, last=mean(r["last"] for r in diff) >= -2.5-1e-8)
    result.update(response_checks=check, support_followup=all(check.values()), transfer_bytes=size)
    for name, data in (("vs-uniform", comparisons), ("layers", layers), ("stages", progress)):
        save(out, name, data)
    (out/"decision.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print("followup", result["support_followup"], "bytes", size)
    print((out/"vs-uniform.csv").read_text())


if __name__ == "__main__":
    analyze()
