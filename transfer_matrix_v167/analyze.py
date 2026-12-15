"""Paired endpoints, audited references, and separate progress and reference decisions."""
import csv
import json
from pathlib import Path
import random
import runpy
from statistics import mean,median

root = Path(__file__).resolve().parent.parent
lib = runpy.run_path(str(root/"transfer_matrix_v166"/"analyze.py"))
cfg,out,write = (lib[k] for k in ("cfg","out","write"))
main = cfg["primary"]
old_fields = list(lib["metrics"])
lib["metrics"].extend(("pair_score","conditional_auc"))
keys = ("t1","old","new","avg","af","old_in","new_in","old_lost","new_lost",
        "auroc","center","separation","pair_score","conditional_auc")


def read(directory,name):
    return json.loads((directory/name).read_text())


def original(name):
    g,i,j = [read(root/("transfer_matrix_v166"+q)/"results",name) for q in "gij"]
    assert all(g[k] == i[k] == j[k] for k in lib["keys"])
    assert all(i[k] == j[k] == cfg[k] for k in ("fit","valid"))
    fof = i["external"]["fogo"]
    assert all(s["rates"] == [5e-5,5e-5,5e-6] for s in fof)
    assert fof[0]["state"]["centers"] == fof[1]["loaded"]["centers"] > 0
    assert all(s["settings"]["lr"] == 2.5e-5 for s in j["external"]["adam"])
    return dict(g,first=g["starts"][g["origin"]["adaptive"]],
                external={**g["external"],**i["external"],**j["external"]})


def match():
    order_ids = cfg["pairs"]
    assert cfg["frozen"] and cfg["reference"]=="fogo" and cfg["split"]=="development"
    assert len({i for i,s in order_ids}) == len({s for i,s in order_ids}) == len(order_ids)
    assert cfg["gate"]==dict(old=.5,new=-1,avg=0,win=len(order_ids)//2+1)
    assert set(out.glob("pair-*.json")) == {out/f"pair-{o}.json" for o,s in order_ids}
    if (out/"check.json").exists():
        assert read(out,"check.json")["gate"]=="pass"
    inputs = []
    for o,s in order_ids:
        name = f"pair-{o}.json"
        x = read(out,name)
        assert (o,s,"development") == (x["order"],x["seed"],x["split"])
        assert [len(v) for v in x["classes"]] == [10,10] and len(set(sum(x["classes"],[])))==20
        assert x["fit"]==cfg["fit"] and x["valid"]==cfg["valid"]
        assert list(x["arms"])==cfg["arms"]
        assert x["starts"]["0"]["steps"]==540 and x["moments"]["0"]["count"]==96
        assert x["starts"]["0"]["law"]["count"] == 21*540
        for a,t in x["arms"].items():
            assert t["steps"]==495 and len(t["score"])==2 and x["origin"][a]=="0"
            assert t["diagnostics"]["persistent"]["count"]==20*495
            assert t["diagnostics"]["fresh"]["count"]==495
            assert 0 < t["audit_pair"]["conditional_count"] <= 500**2
        if cfg.get("fresh_pairs"):
            ref = dict(x,first=x["starts"]["0"])
        else:
            ref = original(name)
        assert all(x[k]==ref[k] for k in lib["keys"])
        assert set(ref["external"])=={"fogo","muon","adam"}
        for a,stages in ref["external"].items():
            assert [t["steps"] for t in stages]==cfg["steps"] and "competition" in stages[1]
        previous = read(root/cfg["origin_dir"]/"results",name) if cfg.get("reuse",False) else x
        assert all(x[k]==previous[k] for k in lib["keys"])
        assert x["starts"]["0"]["score"]==previous["starts"]["0"]["score"]
        if not cfg.get("fresh_pairs"):
            assert ref["first"]["score"] == previous["starts"]["0"]["score"]
            assert ref["arms"]["adaptive"]["score"]==previous["arms"]["adaptive"]["score"]
            assert ref["arms"]["adaptive"]["competition"]==previous["arms"]["adaptive"]["competition"]
        inputs.append((x,previous,ref))
    return inputs


def endpoint(record,arm):
    if arm in record["external"]:
        return lib["make_row"](record,arm)
    t = record["arms"][arm]
    r = lib["make_row"](dict(record,first=record["starts"][record["origin"][arm]]),arm)
    r.update({k:round(t["audit_pair"][k],9) for k in ("pair_score","conditional_auc")})
    assert 0<=r["pair_score"]<=r["auroc"]+1e-7 and 0<=r["conditional_auc"]<=100
    return r


def data(inputs):
    table = {}
    for x,previous,ref in inputs:
        arms = {a:x for a in cfg["arms"]}
        if "adaptive" not in arms:
            arms["adaptive"] = previous
        for a in cfg.get("other_controls",[]):
            arms[a] = previous
        arms.update({a:ref for a in ("fogo","muon","adam")})
        for a,source in arms.items():
            row = endpoint(source,a)
            for key in ("t1","old","new","old_in","new_in","old_cross","new_cross"):
                assert 0<=row[key]<=100 and abs(row[key]*5-round(5*row[key]))<1e-7
            table.setdefault(a,[]).append(row)
    if not cfg.get("fresh_pairs"):
        with (root/"transfer_matrix_v166j"/"results"/"streams.csv").open() as f:
            previous = {(r["arm"],int(r["order"])):r for r in csv.DictReader(f)}
        for a in ("adaptive","fogo","muon","adam"):
            for r in table[a]:
                old = previous[a,r["order"]]
                assert int(old["seed"])==r["seed"]
                for k in old_fields:
                    if a=="adaptive" and k in ("ms","mean_ms","seconds","t1_seconds","mib"):
                        continue
                    assert float(old[k]) == r[k],(a,k,r["order"])
    return table


def compare(table):
    write("streams.csv",[r for batch in zip(*table.values()) for r in batch])
    write("summary.csv",[lib["summarize"](v,dict(arm=a)) for a,v in table.items()])
    pairs,stats = {},{}
    for a,b in cfg["comparisons"]:
        diffs = [lib["delta"](x,y) for x,y in zip(table[a],table[b])]
        pairs[a,b] = diffs
        s = lib["summarize"](diffs,dict(arm=a,ref=b),paired=True)
        for key in keys:
            vals = [r[key] for r in diffs if r[key] is not None]
            s[key+"_median"] = round(median(vals),9) if vals else None
        stats[a,b] = s
    write("effects.csv",[r for d in pairs.values() for r in d])
    write("contrasts.csv",list(stats.values()))
    opts = cfg["bootstrap"]
    n = len(cfg["pairs"])
    gen = random.Random(opts["seed"])
    ids = [tuple(gen.choices(range(n),k=n)) for _ in range(opts["draws"])]
    intervals = []
    for (a,b),diffs in pairs.items():
        for k in keys:
            values = [d[k] for d in diffs]
            if None in values:
                assert all(v is None for v in values)
                continue
            means = sorted(sum(map(values.__getitem__,i))/n for i in ids)
            intervals.append(dict(arm=a,ref=b,metric=k,mean=round(mean(values),9),
                                  low=round(means[int(.025*len(ids))],9),
                                  high=round(means[int(.975*len(ids))-1],9),
                                  positive=sum(v>0 for v in values),negative=sum(v<0 for v in values),
                                  both_up=sum(r["old"]>0 and r["new"]>0 for r in diffs)))
    write("intervals.csv",intervals)
    return stats


def decide(stats):
    def check(v):
        return dict(**lib["evaluate"](v,cfg["gate"],"old"),less_forgetting=v["af"]<0)
    f = stats[main,"fogo"]
    p = stats[main,"adaptive"]
    reference = check(f)
    incremental = dict(**check(p),new_advantage_over_fogo=f["new"]>0,
                       less_old_competition_loss=p["old_lost"]<0)
    prior_gap = stats["adaptive","fogo"]["af"]
    assert abs(prior_gap+p["af"]-f["af"])<1e-7
    result = dict(primary=main,reference="fogo",pairs=len(cfg["pairs"]),
                  fresh_pairs=cfg.get("fresh_pairs",False),reference_checks=reference,
                  reference_pass=all(reference.values()),progress_checks=incremental,
                  progress_pass=all(incremental.values()),prior_af_gap=prior_gap,af_gap=f["af"],
                  retained_new_advantage=f["new"]>0)
    (out/"decision.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


def analyze():
    inputs = match()
    print("valid",len(inputs),"paired streams",flush=True)
    table = data(inputs)
    rows = []
    for x,_,_ in inputs:
        for a,y in x["arms"].items():
            for kind in ("persistent","fresh"):
                for k,v in y["action"].get(kind,{}).items():
                    rows.append(dict(order=x["order"],seed=x["seed"],arm=a,kind=kind,metric=k,value=v))
    if rows:
        write("mechanism.csv",rows)
    decide(compare(table))


if __name__=="__main__":
    analyze()
