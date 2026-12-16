"""Compare the two development branches only after both pairs are complete."""
import json
from pathlib import Path
from statistics import mean
import sys

here = Path(__file__).resolve().parent
base = here.parent/"hundred_development_v181"
out = here/"results"
sys.path.insert(0,str(here.parent/"cifar_transfer_v180"))
from metrics import read, save, score, compare

geometry = read(here/"checks.json")["interface"]
dims = geometry["shapes"]
size = geometry["channel_bytes"]
assert size == sum(4*c*c for c, _ in dims) == 6979620


def verify(s):
    items = s["exposure"]
    if s["stage"] == 10:
        assert not items and s["optimizer_history"] == 0
    else:
        assert s["optimizer_history"] == size
        assert [[z["d"], z["width"]] for z in items] == dims
        assert [z["patches"] for z in items] == [4096]*20+[512]*2
        for i, z in enumerate(items):
            assert z["matrix"] == i and z["energy"] > 0 and z["price"] >= 0
            assert 0 <= z["after"] <= min(z["before"],.03)+2e-6 and 0 < z["gain_sq"] <= 1.00001
    if s["stage"] > 1:
        assert 0 < s["checks"]["weight_ratio"] < 1.00001 and s["checks"]["mean_work"] > 0


def analyze():
    plan, old = read(here/"plan.json"), read(base/"plan.json")
    assert all(plan[k] == old[k] for k in
               ("source", "partition", "heldout", "rate", "target", "tolerance", "ap_gain"))
    arms = ["channel", "direction"]
    assert plan["rules"] == arms*2
    assert plan["jobs"] == [[3,3,0,s,1] for s in (83101,83102) for _ in arms]
    assert all((out/f"run-{j}.json").is_file() and
               (base/"results"/f"run-{j+4}.json").is_file() for j in range(4))
    rows = [read(out/f"run-{j}.json") for j in range(4)]
    refs = {i:read(base/"results"/f"run-{i}.json") for i in range(4,8)}
    assert all(r["job"] == old["jobs"][i] and r["gpu"] == old["devices"][i] == 4 for i,r in refs.items())
    result, diffs, layers, stages, eligible = {}, [], [], [], []
    for offset, method in enumerate(arms):
        pairs = []
        for i in (4,6):
            j = i-4+offset
            orig, x = refs[i+1], rows[j]
            seed = x["job"][3]
            assert x["job"] == orig["job"] and x["info"] == orig["info"]
            assert x["stages"][0]["all"] == orig["stages"][0]["all"]
            assert x["stages"][0]["lr"] == orig["stages"][0]["lr"]
            for s in x["stages"]:
                c = s["checks"]
                ratio = c.get("weight_ratio",1.)
                if method == "direction":
                    assert abs(ratio-1.) < 2e-5
                stages.append(dict(method=method, seed=seed, stage=s["stage"], learn=100*s["all"][-1],
                                   norm=c["mean"]["norm"], cos=c["mean"]["gradient_cos"],
                                   weight_ratio=ratio, seconds=s["secs"], exit_s=s["exit_s"]))
                layers.extend(dict(method=method, seed=seed, stage=s["stage"], **z) for z in s["exposure"])
            for k in range(len(dims)):
                a = [s["exposure"][k]["gain_sq"] for s in x["stages"][:-1]]
                assert all(v <= u + 2e-6 for u,v in zip(a, a[1:]))
            pairs.append(((i, refs[i], 4), (j, x, 4)))
            r = score(orig, old, i+1, [], 3, "rms", 4, "development")
            y = score(x, plan, j, [], 3, method, 4, "development", verify)
            diffs.append(dict(method=method, seed=seed, **{k:y[k]-r[k] for k in
                              ("ap","old","learn","af","last","first","end_af","elapsed_min")}))
        dec = compare(here,3,pairs,"development",method+"-",method,verify)
        a = [z for z in diffs if z["method"] == method]
        delta = mean(z["ap"] for z in a)
        control = dict(both_ap=all(z["ap"]>1e-8 for z in a), mean_ap=delta>=1.-1e-8,
                       mean_old=mean(z["old"] for z in a)>1e-8)
        if dec["passed"] and all(control.values()):
            eligible.append((method,delta))
        result[method] = dict(versus_reference=dec, versus_uniform=control)
    assert len(layers) == 792 and len(stages) == 40
    choice = eligible[0][0] if eligible else None
    if len(eligible)==2 and eligible[1][1] > eligible[0][1]+.5+1e-8:
        choice = eligible[1][0]
    result.update(selection=choice, transfer_bytes=size)
    (out/"decision.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    for k, data in (("layers",layers),("stages",stages),("vs-uniform",diffs)):
        save(out,k,data)
    print("selection", choice)
    print((out/"vs-uniform.csv").read_text())


if __name__ == "__main__":
    analyze()
