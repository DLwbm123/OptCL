"""Descriptive two-seed comparisons. Run analyze.py first for the predeclared decision."""
import json
from pathlib import Path
from statistics import mean,stdev
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_stream_v229.analyze import write,load,prior
from matrix_trajectory_v228.fixed_groups import summary,transitions

if __name__=="__main__":
    dst = here/"results"
    status = load(dst/"decision.json")
    main = [load(here.parent/"matrix_split_v230/results/run-0.json"),load(dst/"run-1.json")]
    controls = [load(dst/f"run-{i}.json") for i in (0,2)]
    all_rows,means,deltas = [],[],[]
    data = {"split":main,"both":controls}
    for tag in ("reference","rms","path","free","absolute","matched","double"):
        data[tag] = [prior("ten",i,tag) for i in (0,1)]
    metrics = {}
    for name,pair in data.items():
        for i,row in enumerate(pair):
            seed = row["job"][3]
            assert seed==73621+i and row["rule"]==name
            assert row["info"]==main[i]["info"] and row["recipe"]==main[i]["recipe"]
            for s,t in zip(row["stages"],main[i]["stages"],strict=True):
                assert all(s[k]==t[k] for k in ("draws","stored_groups","epochs","steps"))
            v = summary(row,transitions(row))
            assert abs(5*v["AP"]-4*v["old"]-v["last"])<1.e-7
            assert abs(5*v["learn"]-4*(v["old"]+v["end_loss"])-v["last"])<1.e-7
            metrics[name,i] = v
            all_rows.append(dict(rule=name,seed=seed,**v))
            if name!="split":
                deltas.append(dict(against=name,seed=seed,**{k:metrics["split",i][k]-v[k] for k in v}))
        means.append(dict(rule=name,n=2,**{k:mean(metrics[name,i][k] for i in (0,1)) for k in v},
                          AP_sd=stdev(metrics[name,i]["AP"] for i in (0,1))))
    for k,d in status["split_minus_matched"].items():
        assert abs(mean(x[k] for x in deltas if x["against"]=="both")-d)<1.e-7
    write(dst,"by_seed",all_rows)
    write(dst,"by_rule",means)
    write(dst,"relative",deltas)
    for r in means:
        print(r["rule"],*[round(r[k],4) for k in ("AP","AP_sd","old","AF","learn","last","full")])
