"""Resolve all four methods on the same 24 streams before reading any scores."""
import csv
import json
from pathlib import Path
import runpy
from statistics import median

root = Path(__file__).resolve().parent.parent
core = runpy.run_path(str(root/"transfer_matrix_v166e"/"analysis.py"))
cfg, out, lib, write = (core[k] for k in ("cfg","out","lib","write"))
original = root/cfg["parent"]
supplement = root/cfg["reference_run"]


def matched():
    expected = {f"pair-{i}.json" for i,s in cfg["pairs"]}
    assert cfg["frozen"] and len(expected) == len(cfg["pairs"]) == 24
    assert cfg["reference"] == "fogo" and cfg["secondary"] == ["muon","adam"]
    for folder in (original, supplement, Path(".")):
        prior = json.loads((folder/"lock.json").read_text())
        assert all(cfg[k] == prior[k] for k in (
            "dataset","split","steps","pairs","epochs","batch","clip","bootstrap","gate","primary"))
        assert {f.name for f in (folder/"results").glob("pair-*.json")} == expected
    pairs = []
    for order,seed in cfg["pairs"]:
        name = f"pair-{order}.json"
        g,i,j = (json.loads((folder/"results"/name).read_text())
                 for folder in (original, supplement, Path(".")))
        assert all(g[k] == i[k] == j[k] for k in lib["keys"])
        assert (j["order"],j["seed"],j["split"]) == (order,seed,"development")
        assert list(map(len,j["classes"])) == [10,10] and len(set(sum(j["classes"],[]))) == 20
        assert all(i[k] == j[k] == cfg[k] for k in ("fit","valid"))
        assert list(j["external"]) == ["adam"] and g["origin"]["adaptive"] == "0"
        for a,b in ((g["starts"]["0"],g["arms"]["adaptive"]),g["external"]["muon"],
                    i["external"]["fogo"],j["external"]["adam"]):
            assert [a["steps"],b["steps"]] == cfg["steps"]
            assert len(a["score"]) == 1 and len(b["score"]) == 2 and "competition" in b
        settings = dict(lr=cfg["adam_rate"], betas=[.9,.999], eps=1e-8, weight_decay=0)
        assert all(t["settings"] == settings for t in j["external"]["adam"])
        pairs.append((g,i,j))
    return pairs


def main():
    pairs = matched()
    print("matched",len(pairs),"streams with four methods")
    with (supplement/"results"/"streams.csv").open() as f:
        prior = {(r["arm"],int(r["order"])):r for r in csv.DictReader(f)}
    table = {a:[] for a in cfg["arms"]}
    for g,i,j in pairs:
        for arm,source in (("adaptive",g),("fogo",i),("muon",g),("adam",j)):
            row = core["row"](source,{},arm)
            assert all(row[k] is not None for k in lib["metrics"])
            for k in ("t1","old","new","old_in","new_in","old_cross","new_cross"):
                assert 0 <= row[k] <= 100 and abs(row[k]*5-round(row[k]*5)) < 1e-7
            if arm != "adam":
                old = prior[arm,row["order"]]
                assert row["seed"] == int(old["seed"])
                assert all(row[k] == float(old[k]) for k in lib["metrics"])
            table[arm].append(row)
    write("streams.csv",[r for group in zip(*table.values()) for r in group])
    write("summary.csv",[lib["summarize"](v,dict(arm=k)) for k,v in table.items()])
    comparisons, stats = {}, {}
    for a,b in cfg["comparisons"]:
        diff = [lib["delta"](x,y) for x,y in zip(table[a],table[b])]
        comparisons[a,b] = diff
        row = lib["summarize"](diff,dict(arm=a,ref=b),paired=True)
        for k in ("t1","old","new","avg","af"):
            row[k+"_median"] = round(median(r[k] for r in diff),9)
        stats[a,b] = row
    write("effects.csv",[r for group in comparisons.values() for r in group])
    write("contrasts.csv",list(stats.values()))
    core["intervals"](comparisons)
    main_pair = stats[cfg["primary"],cfg["reference"]]
    gate = lib["evaluate"](main_pair,cfg["gate"],"old")
    passed = all(gate.values()) and main_pair["af"] < 0
    known = json.loads((supplement/"results"/"decision.json").read_text())
    assert gate == known["gate"] and passed == known["supplementary_pass"]
    result = dict(n=len(pairs),primary=cfg["primary"],reference=cfg["reference"],
                  secondary=cfg["secondary"],gate=gate,less_forgetting=main_pair["af"] < 0,
                  passed=passed,independent_confirmation=False)
    (out/"decision.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__ == "__main__":
    main()
