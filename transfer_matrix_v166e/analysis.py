"""Resolve the correct first task per arm before any paired differences."""
import csv
import json
import random
import runpy
from pathlib import Path
from statistics import mean

source = Path(__file__).resolve().parent.parent/"transfer_matrix_v166"/"analyze.py"
lib = runpy.run_path(str(source))
cfg, out, write, summarize = (lib[k] for k in ("cfg","out","write","summarize"))
primary = cfg["primary"]


def validate():
    assert cfg["frozen"] and len(set(i for i,s in cfg["pairs"])) == len(cfg["pairs"])
    assert {p.name for p in out.glob("pair-*.json")} == {f"pair-{i}.json" for i,s in cfg["pairs"]}
    mapping = {a:str(i) for i,k in enumerate(cfg["origins"]) for a in k["continuations"]}
    assert list(mapping) == cfg["arms"]
    pairs = []
    for order,seed in cfg["pairs"]:
        name = f"pair-{order}.json"
        x = json.loads((out/name).read_text())
        assert (x["order"], x["seed"], x["split"]) == (order,seed,"development")
        assert len(x["classes"]) == 2 and len(set(sum(x["classes"],[]))) == 20
        assert x["origin"] == mapping and list(x["arms"]) == cfg["arms"]
        for key, v in x["starts"].items():
            assert v["steps"] == cfg["steps"][0] and x["moments"][key]["count"] == 96
            if cfg["origins"][int(key)]["redistribute"]:
                assert v["law"]["count"] == 21*cfg["steps"][0]
        for key,v in x["arms"].items():
            assert v["steps"] == cfg["steps"][1] and v["diagnostics"]["persistent"]["count"] == 20*v["steps"]
        assert list(x["external"]) == cfg["external"]
        prior = {}
        if cfg.get("controls"):
            prior = json.loads((Path("..")/cfg["compare"]/"results"/name).read_text())
            assert all(x[k] == prior[k] for k in lib["keys"])
            assert prior["first"]["steps"] == cfg["steps"][0]
            assert all(prior["arms"][a]["steps"] == cfg["steps"][1] for a in cfg["controls"] if a!="muon")
        ext = x["external"] or prior["external"]
        assert [v["steps"] for v in ext["muon"]] == cfg["steps"]
        pairs.append((x,prior))
    return pairs


def row(x, prior, name):
    if name in cfg.get("controls", []):
        return lib["make_row"](prior,name)
    if name in x["external"]:
        return lib["make_row"](x,name)
    return lib["make_row"]({**x,"first":x["starts"][x["origin"][name]]},name)


def intervals(data):
    n = len(cfg["pairs"])
    opts = cfg["bootstrap"]
    rng = random.Random(opts["seed"])
    ids = [tuple(rng.choices(range(n),k=n)) for _ in range(opts["draws"])]
    low,high = int(.025*len(ids)),int(.975*len(ids))-1
    results = []
    for (a,b), diffs in data.items():
        assert [u["order"] for u in diffs] == [v[0] for v in cfg["pairs"]]
        for k in ["t1","old","new","avg","af","old_in","new_in","old_lost","new_lost",
                  "center","auroc","separation"]:
            values = [d[k] for d in diffs]
            dist = sorted(sum(map(values.__getitem__,idx))/n for idx in ids)
            results.append(dict(arm=a,ref=b,metric=k,mean=round(mean(values),9),
                                low=round(dist[low],9),high=round(dist[high],9),
                                positive=sum(v>0 for v in values),negative=sum(v<0 for v in values),
                                both_up=sum(r["old"]>0 and r["new"]>0 for r in diffs)))
    write("intervals.csv",results)


def analyze():
    pairs = validate()
    print("validated",len(pairs),"complete pairs")
    names = cfg["arms"]+cfg.get("controls",[])+cfg["external"]
    assert len(set(names)) == len(names)
    table = {a:[row(x,prior,a) for x,prior in pairs] for a in names}
    write("streams.csv",[r for g in zip(*table.values()) for r in g])
    write("summary.csv",[summarize(t,dict(arm=a)) for a,t in table.items()])
    write("diagnostics.csv",[dict(order=x["order"],arm=a,block=b,**item)
          for x,_ in pairs for a,v in x["arms"].items() for b,item in v["diagnostics"].items()])
    write("first.csv",[dict(order=x["order"],origin=i,degree=cfg["origins"][int(i)]["degree"],
                              redistribute=cfg["origins"][int(i)]["redistribute"],
                              t1=v["score"][0]["seen"],ms=v["ms"],seconds=v["seconds"],
                              max_error=v["law"].get("max_error"),norm_ratio=v["law"].get("norm_ratio"),
                              active=v["law"].get("active"),history_bytes=x["moments"][i]["bytes"],
                              boundary_seconds=x["moments"][i]["total_seconds"])
                        for x,_ in pairs for i,v in x["starts"].items()])
    effects, contrasts = {}, {}
    for a,b in cfg["comparisons"]:
        diffs = [lib["delta"](u,v) for u,v in zip(table[a],table[b])]
        effects[a,b] = diffs
        contrasts[a,b] = summarize(diffs,dict(arm=a,ref=b),paired=True)
    if {"uniform","early","high","spread"}.issubset(table):
        inter = []
        for u,v in zip(effects["uniform","high"],effects["early","spread"]):
            inter.append(dict(order=u["order"],seed=u["seed"],arm="interaction",ref="zero",
                              **{k:round(u[k]-v[k],9) for k in lib["metrics"]}))
        effects["interaction","zero"] = inter
        contrasts["interaction","zero"] = summarize(inter,dict(arm="interaction",ref="zero"),paired=True)
    write("effects.csv",[r for rows in effects.values() for r in rows])
    write("contrasts.csv",list(contrasts.values()))
    intervals(effects)
    m, j = contrasts[primary,"muon"], contrasts[primary,"joint"]
    gm = lib["evaluate"](m,cfg["gate"],"old")
    gj = lib["evaluate"](j,cfg["gate_new"],"new")
    answer = dict(primary=primary,n=len(pairs),muon=gm,joint=gj,original_gate=all(gm.values()),
                  recovery_gate=all(gj.values()),less_forgetting=m["af"]<0,
                  joint_decision=all(gm.values()) and all(gj.values()) and m["af"]<0)
    (out/"decision.json").write_text(json.dumps(answer,indent=2)+"\n")
    print(answer)
