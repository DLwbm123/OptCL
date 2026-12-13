"""Leave the original scores intact. Replace only A grouping in all six text streams."""
import json
from statistics import mean
from analyze import cfg,out,save,reader

metrics=("old","new","avg","new_cross","new_cross_won","new_cross_lost","check_cross")


def read(name,i):
    return json.loads((out/f"{name}-{i:02d}.json").read_text())


def run():
    rowdata=[]
    sensitivity=[]
    for i in range(1,19):
        row=read("pair",i)
        group,=[k for k,v in cfg["cohorts"].items() if row["order"] in v]
        other=read("width",i) if row["kind"]=="language" else row
        assert (row["kind"],row["order"],row["seed"])==(other["kind"],other["order"],other["seed"])
        for panel in ("old","new","check"):
            assert row["arms"]["base"][panel]==other["arms"]["base"][panel]
        assert sum(other["plan"]["missed"].values())==other["arms"]["base"]["risk"]["n"]-other["arms"]["base"]["risk"]["cross"]
        for variant,sample in (("original",row),("fixed",other)):
            base=sample["arms"]["base"]
            plan=sample["plan"]
            ref=plan["records"]["pool"]["written"]
            for arm in ("integer_repair","integer_exchange"):
                m=plan["records"][arm]["written"]
                assert m["teacher"]>=ref["teacher"]
                if arm=="integer_repair":
                    assert m["repair"]>=ref["repair"]
            for arm,obs in sample["arms"].items():
                s=reader["prior"]["score"](obs,base,sample["kind"])
                rowdata.append(dict(variant=variant,arm=arm,i=i,cohort=group,kind=sample["kind"],order=sample["order"],
                       width=plan.get("common_width",""),missed_halves=sum(plan["missed"].values()),
                       missed_panel=base["risk"]["n"]-base["risk"]["cross"],**{k:s[k] for k in metrics}))
    idx={(r["variant"],r["i"],r["arm"]):r for r in rowdata}
    for variant in ("original","fixed"):
        for group in ("first","repeat","language","all"):
            use=[r for r in rowdata if r["variant"]==variant and r["arm"]=="integer_repair"
                 and group in (r["cohort"],r["kind"],"all")]
            for base in ("base","pool","local","integer_exchange","repair"):
                changes=[dict(**{k:r[k]-idx[variant,r["i"],base][k] for k in metrics}) for r in use]
                delta={k:mean(r[k] for r in changes) for k in metrics}
                sensitivity.append(dict(variant=variant,group=group,against=base,n=len(use),**delta))
    save("width_scores",[r for r in rowdata if r["kind"]=="language"])
    save("sensitivity",sensitivity)
    for r in sensitivity:
        if r["variant"]=="fixed" and r["against"]=="pool":
            print(r["group"],*(round(r[k],4) for k in ("old","new","avg","new_cross")))


if __name__=="__main__":
    run()
