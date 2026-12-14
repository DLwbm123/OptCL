"""Verify repeated endpoints and evaluate main effects and interaction on complete pairs."""
import json
import random
import runpy
from pathlib import Path
from statistics import mean

base_dir = Path(__file__).resolve().parent.parent
lib = runpy.run_path(str(base_dir/"transfer_matrix_v166"/"analyze.py"))
write, cfg, out = (lib[k] for k in ("write","cfg","out"))
primary = cfg["primary"]
columns = ["old","new","avg","af","t1","old_in","new_in","old_lost","new_lost",
           "auroc","center","separation","centered_old","centered_new","centered_avg",
           "offset","offset_std"]


def prepared(x, name):
    row = lib["make_row"](x,name)
    if name in x["arms"]:
        v = x["arms"][name]
        assert v["initial"] == ("mode" if name in ["null","both"] else "base")
        row.update(v["counterfactual"])
        row["centered_avg"] = (row["centered_old"]+row["centered_new"])/2
    return row


def verify(samples):
    checks = []
    for x in samples:
        src = base_dir/cfg["compare"]/"results"/f"pair-{x['order']}.json"
        prior = json.loads(src.read_text())
        assert x["first"]["score"] == prior["first"]["score"]
        for name in ("joint","spread"):
            for field in ("score","competition"):
                assert x["arms"][name][field] == prior["arms"][name][field]
        for tag, item in [("first",x["first_modes"])]+[(k,x["arms"][k]["modes"]) for k in ["null","both"]]:
            assert sum(r["count"] for r in item["blocks"]) == 21
            checks.append(dict(order=x["order"],phase=tag,persistent=sum(r["active"] for r in item["blocks"][:-1]),
                               fresh=item["blocks"][-1]["active"],error=item["max_progress_error"],
                               old_action=item["max_old_action"],max_ratio=item["max_step_ratio"]))
    write("triggers.csv",checks)


def factors(values):
    n = len(values)
    opt = cfg["bootstrap"]
    rng = random.Random(opt["seed"])
    indices = [tuple(rng.choices(range(n),k=n)) for _ in range(opt["draws"])]
    plans = {a+"-"+b: [(a,1),(b,-1)] for a,b in
             (("null","joint"), ("null","muon"), ("both","joint"), ("both","muon"),
              ("spread","joint"), ("both","spread"), ("both","null"))}
    plans["interaction"] = [("both",1),("null",-1),("spread",-1),("joint",1)]
    table, detail, stats = [], [], {}
    for tag, coeffs in plans.items():
        current = [k for k in columns if all(k in values[0][a] for a,c in coeffs)]
        diffs = [dict(order=u["joint"]["order"],contrast=tag,
                      **{k:round(sum(c*u[a][k] for a,c in coeffs),9) for k in current}) for u in values]
        detail.extend({**r,**{k:r.get(k) for k in columns}} for r in diffs)
        s = {}
        for k in current:
            v = [r[k] for r in diffs]
            dist = sorted(sum(map(v.__getitem__,ind))/n for ind in indices)
            s[k] = round(mean(v),9)
            s[k+"_wins"] = sum(a>0 for a in v)
            lo, hi = int(.025*len(indices)),int(.975*len(indices))-1
            table.append(dict(contrast=tag,metric=k,mean=s[k],low=round(dist[lo],9),high=round(dist[hi],9),
                              positive=s[k+"_wins"],negative=sum(a<0 for a in v)))
        stats[tag] = s
    write("factors.csv",detail)
    write("intervals.csv",table)
    return stats


def decision(stats):
    evaluate = lib["evaluate"]
    report = {}
    for a in ("null","both"):
        m, j = stats[a+"-muon"], stats[a+"-joint"]
        gm, gj = evaluate(m,cfg["gate"],"old"), evaluate(j,cfg["gate_new"],"new")
        report[a] = dict(muon=gm,joint=gj,less_forgetting=m["af"] < 0,
                         passes=all(gm.values()) and all(gj.values()) and m["af"] < 0)
    check = stats["both-spread"]
    g = evaluate(check,cfg["gate"],"old")
    report["incremental"] = dict(spread=g,less_forgetting=check["af"] < 0,
                                 passes=report["both"]["passes"] and all(g.values()) and check["af"] < 0)
    old = json.loads((out/"decision.json").read_text())
    assert old["primary"] == primary and report[primary]["passes"] == old["joint_decision"]
    (out/"decisions.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    raw = lib["load_pairs"]()
    verify(raw)
    lib["main"]()
    values = [{a:prepared(x,a) for a in cfg["arms"]+["muon"]} for x in raw]
    write("counterfactual.csv", [u[a] for u in values for a in cfg["arms"]])
    decision(factors(values))
