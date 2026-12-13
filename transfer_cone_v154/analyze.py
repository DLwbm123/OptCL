"""Fold-averaged paired readout, separating deployable branches from information diagnostics."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
out = root/"results"
cfg = json.loads((root/"lock.json").read_text())
arms = cfg["arms"]+cfg["audit"]
gate = cfg["gate"]
eps = gate["eps"]


def save(stem,rows):
    with (out/(stem+".csv")).open("w",newline="") as fp:
        w = csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def scores(obs,base):
    r = {}
    for key,x in obs.items():
        n = x["n"]
        assert n==base[key]["n"] and 0<=x["correct"]<=x["restricted"]<=x["within"]<=n
        assert x["correct"]-base[key]["correct"]==x["won"]-x["lost"]
        r[key] = 100*x["correct"]/n
        for f in ("won","lost","other","outside","within","restricted"):
            r[key+"_"+f] = 100*x[f]/n
        r[key+"_cross"] = r[key+"_within"]-r[key+"_restricted"]
        r[key+"_rest"] = r[key+"_restricted"]-r[key]
        r[key+"_ce"] = x["ce"]
    r["avg"] = (r["new"]+r["old"])/2
    assert all(math.isfinite(v) for v in r.values())
    return r


def controls(tag,source,fold,s,diagnostics,path):
    assert 0<=s["lower"]<=s["upper"]+1.e-10<=1.+1.e-8
    degenerate = min(s["capacity_old"],s["capacity_new"])==0
    facts = {k:v for k,v in s.items() if k!="records"}
    diagnostics.append(dict(**tag,source=source,fold=fold,degenerate=degenerate,**facts))
    for a,d in s["records"].items():
        assert d["norm_error"]<1.e-5
        if d["accepted"]:
            assert d["native"]<=0
        if a=="maximin":
            if degenerate:
                assert d["actual"]==0.
            else:
                f = min(d["fraction_old"],d["fraction_new"])
                assert abs(f-s["lower"])<1.e-4
                assert not d["accepted"] or f>=0.
        path.append(dict(**tag,source=source,fold=fold,arm=a,**d))


def run():
    assert len(list(out.glob("pair-??.json")))==9
    folds,pairs,diagnostics,path,timing = [],[],[],[],[]
    for i in range(1,10):
        p = json.loads((out/f"pair-{i:02d}.json").read_text())
        assert p["split"]=="development" and p["i"]==i
        assert p["kind"]==cfg["settings"][(i-1)%3]
        assert [p["order"],p["seed"]]==cfg["pairs"][(i-1)//3]
        lang = p["kind"]=="language"
        assert p["steps"]==cfg["steps"]["language" if lang else "vision"]
        tag = {k:p[k] for k in ("i","kind","order","seed")}
        timing.append(dict(**tag,**{k:p[k] for k in ("seconds","peak_mib","choose_seconds","offline_seconds")}))
        controls(tag,"proxy",-1,p["plan"],diagnostics,path)
        assert len(p["folds"])==2
        for j,f in enumerate(p["folds"]):
            assert f["k"]==j and list(f["arms"])==arms
            assert f["n_source"]==(120 if lang else 150)
            assert f["n_held"]==(150 if lang else 250)
            for name,info in f["offline"].items():
                controls(tag,name,j,info,diagnostics,path)
            base = f["arms"]["base"]
            ref = scores(base,base)
            assert base["old"]["n"]==f["n_held"]
            for arm,obs in f["arms"].items():
                v=scores(obs,base)
                if j==1 and arm in cfg["arms"]:
                    for panel in ("new","check"):
                        assert obs[panel]==p["folds"][0]["arms"][arm][panel]
                folds.append(dict(**tag,arm=arm,offline=arm in cfg["audit"],fold=j,
                      **v,**{"delta_"+k:v[k]-ref[k] for k in v}))
        for arm in arms:
            group = [r for r in folds if r["i"]==i and r["arm"]==arm]
            assert len(group)==2
            values = {k:mean(r[k] for r in group) for k in list(group[0])[7:]}
            pairs.append(dict(**tag,arm=arm,offline=arm in cfg["audit"],**values))

    summary = []
    for key,groups in (("all",["all"]),("kind",cfg["settings"]),("order",[p[0] for p in cfg["pairs"]])):
        for target in groups:
            for arm in arms:
                group = [r for r in pairs if r["arm"]==arm and (key=="all" or r[key]==target)]
                assert len(group)==(9 if key=="all" else 3)
                values = {k:mean(r[k] for r in group) for k in list(group[0])[6:]}
                summary.append(dict(group=key,name=target,arm=arm,offline=arm in cfg["audit"],**values,
                        wins=sum(r["delta_old"]>eps for r in group),
                        within_wins=sum(r["delta_old_within"]>eps for r in group),
                        both=sum(r["delta_old"]>eps and r["delta_new"]>=-eps for r in group),
                        unsafe=sum(r["delta_new"]<gate["worst_new"]-eps for r in group),
                        worst=min(r["delta_new"] for r in group)))
    overview = {r["arm"]:r for r in summary if r["group"]=="all"}
    def basic(a):
        r = overview[a]
        models = [x for x in summary if x["group"]=="kind" and x["arm"]==a]
        assert len(models)==3
        return dict(old=r["delta_old"]>=gate["old"]-eps,wins=r["wins"]>=gate["wins"],
             models=all(x["delta_old"]>eps for x in models),within=r["delta_old_within"]>eps,
             within_wins=r["within_wins"]>=gate["wins"],new=r["delta_new"]>=gate["mean_new"]-eps,
             worst=r["unsafe"]==0)
    main,raw = overview["maximin"],overview["raw"]
    primary = dict(**basic("maximin"),reference=raw["delta_old"]>eps,
             retain=main["old"]-raw["old"]>=gate["retain"]-eps,
             improve=main["new"]-raw["new"]>=gate["improve"]-eps,
             fixed=main["avg"]>overview["fixed"]["avg"]+eps,
             normalized=main["avg"]>overview["normalized"]["avg"]+eps)
    idx = {(s["i"],s["arm"]):s for s in pairs}
    effects = []
    for a,b in (("maximin","fixed"),("maximin","normalized"),("maximin","raw"),
                ("soft_maximin","maximin"),("label_maximin","soft_maximin"),
                ("label_maximin","maximin"),("soft_fixed","fixed"),("label_fixed","soft_fixed")):
        for metric in ("old","old_within","new","new_within","avg","old_ce","new_ce"):
            z = [idx[i,a][metric]-idx[i,b][metric] for i in range(1,10)]
            effects.append(dict(arm=a,minus=b,metric=metric,mean=mean(z),
                positive=sum(x>eps for x in z),negative=sum(x< -eps for x in z)))
    soft = overview["soft_maximin"]
    n = next(r["positive"] for r in effects if r["arm"]=="soft_maximin" and r["metric"]=="old")
    answer = dict(primary=primary,expand=all(primary.values()),
        diagnostic={a:basic(a) for a in cfg["audit"]},
        input_advantage=soft["old"]-main["old"]>=gate["source"]-eps and n>=gate["wins"]
                          and soft["new"]-main["new"]>=gate["retain"]-eps,
        degenerate=sum(s["degenerate"] for s in diagnostics))
    for key,rows in (("paired",pairs),("summary",summary),("folds",folds),("bounds",diagnostics),
                     ("actions",path),("contrasts",effects),("timing",timing)):
        save(key,rows)
    (out/"decision.json").write_text(json.dumps(answer,indent=2)+"\n")
    print(answer)


if __name__=="__main__":
    run()
