"""All contrasts are paired within the replayed stream. Standard library only."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
out = root/"results"
cfg = json.loads((root/"lock.json").read_text())
gate = cfg["test_rule"]
eps = gate["eps"]


def store(name,rows):
    with (out/(name+".csv")).open("w",newline="") as fp:
        w = csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run():
    rows,stats,times = [],[],[]
    assert len(list(out.glob("pair-??.json")))==9
    for i in range(1,10):
        item = json.loads((out/f"pair-{i:02d}.json").read_text())
        tag = {k:item[k] for k in ("i","kind","order","seed")}
        assert item["i"]==i and item["reproduced"] and item["split"]=="development"
        assert [item["order"],item["seed"]]==cfg["pairs"][(i-1)//3]
        assert item["kind"]==cfg["settings"][(i-1)%3]
        times.append(dict(**tag,seconds=item["seconds"],peak_mib=item["peak_mib"]))
        assert list(item["arms"])==cfg["readouts"]
        base = item["arms"]["base"]
        for arm,obs in item["arms"].items():
            r = obs["ranking"]
            p = obs["parts"]
            assert abs(obs["bias"]-p["risk"]["change"])<eps
            assert 0<=r["both"]<=r["eligible"]+eps<=100+eps
            assert r["n_old"]>0 and r["n_new"]>0
            ans = dict(**tag,arm=arm,**r,
                delta_auc=r["auc"]-base["ranking"]["auc"],
                delta_common=r["common"]-r["baseline_common"],
                delta_both=r["both"]-base["ranking"]["both"],
                delta_eligible=r["eligible"]-base["ranking"]["eligible"],
                bias=obs["bias"], gap_diff=p["old"]["change"]-p["new"]["change"])
            for k,s in p.items():
                assert abs(s["delta"]-100*(s["won"]-s["lost"])/s["n"])<eps
                for field in ("delta","placebo","centered","change","actual"):
                    ans[k+"_"+field] = s[field]
            for key in ["delta","centered","placebo"]:
                ans["avg_"+key] = (ans["new_"+key]+ans["old_"+key])/2
            assert all(math.isfinite(v) for v in list(ans.values())[5:])
            if arm=="base":
                assert all(abs(ans[k])<eps for k in ("old_centered","new_centered","old_placebo",
                    "new_placebo","delta_auc","delta_common","delta_both","bias"))
            rows.append(ans)

    for col,groups in (("all",["all"]),("kind",cfg["settings"]),("order",[p[0] for p in cfg["pairs"]])):
        for group in groups:
            for arm in cfg["readouts"]:
                sub = [r for r in rows if r["arm"]==arm and (col=="all" or r[col]==group)]
                assert len(sub)==(9 if col=="all" else 3)
                avg = {k:mean(r[k] for r in sub) for k in list(rows[0])[5:]}
                stats.append(dict(group=col,name=group,arm=arm,n=len(sub),**avg,
                     auc_wins=sum(r["delta_auc"]>eps for r in sub),
                     common_wins=sum(r["delta_common"]>eps for r in sub),
                     both_wins=sum(r["delta_both"]>eps for r in sub),
                     centered_wins=sum(r["old_centered"]>eps for r in sub),
                     worst_centered=min(r["new_centered"] for r in sub)))
    joint = next(r for r in stats if r["arm"]=="joint" and r["group"]=="all")
    models = [r for r in stats if r["arm"]=="joint" and r["group"]=="kind"]
    wins = gate["positive_streams"]
    rank = joint["delta_auc"]>eps and joint["auc_wins"]>=wins and (
        joint["delta_common"]>eps and joint["common_wins"]>=wins)
    centered = (joint["old_centered"]>=gate["min_old"]-eps and joint["centered_wins"]>=wins
        and all(r["old_centered"]>eps for r in models) and joint["new_centered"]>=gate["avg_new"]-eps
        and joint["worst_centered"]>=gate["worst_new"]-eps)
    offset = (joint["old_delta"]>eps and joint["old_placebo"]>=joint["old_delta"]*.5-eps
              and joint["new_placebo"]< -eps)
    decision = dict(replayed=len(times),rank_consistent=rank,centered_supported=centered,
                    shift_sufficient_for_half=offset,independent_training=False)
    store("paired",rows)
    store("summary",stats)
    store("timing",times)
    (out/"decision.json").write_text(json.dumps(decision,indent=2)+"\n")
    print(decision)


if __name__=="__main__":
    run()
