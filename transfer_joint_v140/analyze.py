"""Paired comparisons for the joint linear constraint."""
import csv,json
from statistics import mean
from pathlib import Path
from math import isfinite

cfg=json.loads(Path("lock.json").read_text())
out=Path("results")
eps=1e-8


def save(name,rows):
    with (out/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def scores(z):
    old,new=z
    return dict(old=old["seen"],new=new["seen"],within=old["within"],
                new_within=new["within"],old_ce=old["nll"],new_ce=new["nll"])


def main():
    paired=[]
    checks=[]
    audit=[]
    assert len(list(out.glob("pair-??.json")))==4
    for i in range(1,5):
        p=json.loads((out/f"pair-{i:02d}.json").read_text())
        assert p["i"]==i and p["split"]=="development" and p["fit"]==4200
        assert p["kind"]==cfg["settings"][(i-1)%2] and [p["order"],p["seed"]]==cfg["pairs"][(i-1)//2]
        assert set(p["branches"])==set(cfg["variants"])
        base=p["branches"]["base"]
        ref=scores(base["scores"])
        for arm in cfg["variants"]:
            b=p["branches"][arm]
            assert b["steps"]==495
            s=scores(b["scores"])
            assert all(map(isfinite,s.values()))
            key=dict(i=i,kind=p["kind"],order=p["order"],seed=p["seed"],arm=arm)
            paired.append(dict(**key,initial=p["initial"]["seen"],**s,
                        **{"delta_"+k:v-ref[k] for k,v in s.items()},
                        seconds=b["seconds"],relative=b["seconds"]/base["seconds"],mib=b["mib"]))
            if arm=="base":
                assert b["metrics"] is None and not b["audit"]
                continue
            m=b["metrics"]
            assert m["worst"]<=0 and m["new_change"]<=0 and m["proxy_change"]<=0
            assert 0<=m["changed"]<=m["steps"]-m["rejected"]<=495 and m["steps"]==495
            if arm=="joint":
                assert m["worst_full"]<=0 and m["sum_full"]<=0
            checks.append(dict(**key,**{k:m.get(k,"") for k in
                ("changed","rejected","share","relative","rounding","new_change","worst",
                 "proxy_change","worst_full","sum_full")}))
            assert [r["index"] for r in b["audit"]]==[1,248,495]
            for r in b["audit"]:
                assert r["linear"]<=0
                audit.append(dict(**key,**r,current=r["post"]-r["pre"],full=r["post_full"]-r["pre_full"]))
    summary=[]
    for group in cfg["settings"]+["all"]:
        for arm in cfg["variants"]:
            batch=[r for r in paired if r["arm"]==arm and (group=="all" or r["kind"]==group)]
            summary.append(dict(kind=group,arm=arm,
                 **{k:mean(r[k] for r in batch) for k in ("old","new","delta_old","delta_new","delta_within",
                    "delta_new_within","delta_old_ce","delta_new_ce","relative")},
                 wins=sum(r["delta_old"]>eps for r in batch),
                 worst=min(r["delta_new"] for r in batch),
                 drops=sum(r["delta_new"]<-cfg["gate"]["cost"]-eps for r in batch)))
    allrows={r["arm"]:r for r in summary if r["kind"]=="all"}
    a,v=allrows["joint"],allrows["step"]
    tests=dict(no_large_drop=a["drops"]==0,
        per_model=all(r["delta_old"]>=cfg["gate"]["old"]-eps for r in summary
                       if r["kind"]!="all" and r["arm"]=="joint"),
        wins=a["wins"]>=cfg["gate"]["min_wins"],
        better_worst=a["worst"]>v["worst"]+eps,retention=a["old"]>=v["old"]-1-eps)
    stats={}
    for arm in ["step","joint"]:
        group=[r for r in checks if r["arm"]==arm]
        tests_seen=[r for r in audit if r["arm"]==arm]
        stats[arm]=dict(changed=sum(r["changed"] for r in group),rejected=sum(r["rejected"] for r in group),
            share=mean(r["share"] for r in group),max_linear=max(r["worst"] for r in group),
            **{k+"_up":sum(r[k]>eps for r in tests_seen) for k in ("current","full")})
    d=dict(checks=tests,advance=all(tests.values()),stats=stats)
    for n,rows in [("paired",paired),("summary",summary),("audit",audit),("checks",checks)]:
        save(n,rows)
    (out/"decision.json").write_text(json.dumps(d,indent=2)+"\n")
    print(d)


if __name__=="__main__":
    main()
