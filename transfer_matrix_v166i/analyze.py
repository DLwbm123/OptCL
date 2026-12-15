"""Read only complete matched runs, using the v166g definitions and paired draws."""
import csv
import json
from pathlib import Path
import runpy
from statistics import mean, median

root = Path(__file__).resolve().parent.parent
core = runpy.run_path(str(root/"transfer_matrix_v166e"/"analysis.py"))
cfg, out, lib, write = (core[k] for k in ("cfg","out","lib","write"))
previous = root/cfg["parent"]


def load_matched():
    original = json.loads((previous/"lock.json").read_text())
    assert all(cfg[k] == original[k] for k in (
        "dataset","split","steps","pairs","epochs","batch","clip","bootstrap","gate","primary"))
    expected = {f"pair-{i}.json" for i,s in cfg["pairs"]}
    assert len(expected) == 24 and {f.name for f in out.glob("pair-*.json")} == expected
    pairs = []
    for order,seed in cfg["pairs"]:
        name = f"pair-{order}.json"
        old = json.loads((previous/"results"/name).read_text())
        new = json.loads((out/name).read_text())
        assert all(old[k] == new[k] for k in ("order","seed","classes","split"))
        assert (order,seed,"development") == (new["order"],new["seed"],new["split"])
        assert list(map(len,new["classes"])) == [10,10] and len(set(sum(new["classes"],[]))) == 20
        assert all(new[k] == cfg[k] for k in ("fit","valid"))
        assert list(new["external"]) == ["fogo"] and old["origin"]["adaptive"]=="0"
        for arm in cfg["arms"]:
            if arm in old["external"]:
                stages = old["external"][arm]
            else:
                stages = (old["starts"][old["origin"][arm]],old["arms"][arm])
            assert [r["steps"] for r in stages] == cfg["steps"]
        one,two = new["external"]["fogo"]
        assert [one["steps"],two["steps"]] == cfg["steps"]
        assert one["rates"] == two["rates"] == cfg["rates"]
        assert one["state"]["tasks"] == [0] and two["state"]["tasks"] == [0,1]
        assert one["loaded"] is None and one["state"]["centers"] > 0
        assert all(two["loaded"][k] == one["state"][k] for k in ("banks","tasks","centers"))
        assert two["state"]["centers"] > one["state"]["centers"]
        assert min(one["state"]["bytes"],two["state"]["bytes"]) > 0
        assert len(one["score"]) == 1 and len(two["score"]) == 2 and "competition" in two
        pairs.append((old,new))
    return pairs


def main():
    pairs = load_matched()
    print("matched all",len(pairs),"streams")
    table = {a:[core["row"](x,{},a) for x,_ in pairs] for a in cfg["arms"]}
    table["fogo"] = [lib["make_row"](y,"fogo") for _,y in pairs]
    # Confirm the separate origins of each prior method and the dev-set denominators.
    with (previous/"results"/"streams.csv").open() as f:
        recorded = {(r["arm"],int(r["order"])):r for r in csv.DictReader(f)}
    for arm,rows in table.items():
        for r in rows:
            for k in ("t1","old","new","old_in","new_in","old_cross","new_cross"):
                assert abs(r[k]*5-round(r[k]*5)) < 1e-7 and 0 <= r[k] <= 100
            if arm in cfg["arms"]:
                saved = recorded[arm,r["order"]]
                assert int(saved["seed"]) == r["seed"]
                assert all(float(saved[k]) == r[k] for k in lib["metrics"])
    write("streams.csv",[r for batch in zip(*table.values()) for r in batch])
    write("summary.csv",[lib["summarize"](v,dict(arm=k)) for k,v in table.items()])
    comparisons,stats = {},{}
    for a,b in cfg["comparisons"]:
        d = [lib["delta"](u,v) for u,v in zip(table[a],table[b])]
        comparisons[a,b] = d
        summary = lib["summarize"](d,dict(arm=a,ref=b),paired=True)
        for k in ("t1","old","new","avg","af"):
            summary[k+"_median"] = round(median(r[k] for r in d),9)
        stats[a,b] = summary
    write("effects.csv",[item for d in comparisons.values() for item in d])
    write("contrasts.csv",list(stats.values()))
    core["intervals"](comparisons)
    quality = []
    for old,x in pairs:
        s,t = x["external"]["fogo"]
        quality.append(dict(order=x["order"],seed=x["seed"],steps_t1=s["steps"],steps_t2=t["steps"],
                            t1_bytes=s["state"]["bytes"],t2_bytes=t["state"]["bytes"],
                            t1_centers=s["state"]["centers"],loaded_centers=t["loaded"]["centers"],
                            t2_centers=t["state"]["centers"],t1_freeze_seconds=s["freeze_seconds"],
                            t2_freeze_seconds=t["freeze_seconds"],
                            adaptive_boundary_seconds=old["moments"][old["origin"]["adaptive"]]["total_seconds"]))
    write("transfer.csv",quality)
    m = stats[cfg["primary"],cfg["reference"]]
    gate = lib["evaluate"](m,cfg["gate"],"old")
    result = dict(primary=cfg["primary"],reference=cfg["reference"],n=len(pairs),
                  supplementary=True,original_decision_changed=False,
                  gate=gate,less_forgetting=m["af"] < 0,
                  supplementary_pass=all(gate.values()) and m["af"] < 0)
    (out/"decision.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__ == "__main__":
    main()
