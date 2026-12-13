"""Descriptive replication of fixed v151 arms. The v152 replay adds no new observations."""
import csv
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
out = root/"results"


def read(source):
    with (source/"paired.csv").open() as f:
        return {(r["order"],r["seed"],r["kind"],r["arm"]):r for r in csv.DictReader(f)}


def run():
    first = read(root.parent/"transfer_boundary_v151/results")
    audits = read(root.parent/"transfer_ranking_v152/results")
    second = read(out)
    assert not set(k[:2] for k in first)&set(k[:2] for k in second)
    fixed = ("raw","mean","joint")
    details = []
    for i,source in enumerate((first,second),1):
        for key,row in source.items():
            order,seed,kind,arm = key
            if arm not in fixed:
                continue
            diagnostic = audits[key] if i==1 else row
            if i==1:
                for task in ("old","new"):
                    assert abs(float(row["delta_"+task])-float(diagnostic[task+"_delta"]))<1.e-8
            vals = {k:float(row[k]) for k in ("delta_old","delta_old_within","delta_new",
                     "delta_new_within","delta_avg","delta_old_cross","delta_new_cross","check_lost","new_lost","new_won")}
            vals.update({k:float(diagnostic[k]) for k in ("delta_auc","delta_common",
                "old_placebo","new_placebo","old_centered","new_centered")})
            details.append(dict(cohort=i,order=order,seed=seed,kind=kind,arm=arm,**vals))
    assert len(details)==54
    table = []
    for arm in fixed:
        for subset in (1,2,"all","cnn","transformer","language"):
            group = [r for r in details if r["arm"]==arm and subset in (r["cohort"],"all",r["kind"])]
            n = len(group)
            assert n==(18 if subset=="all" else 9 if isinstance(subset,int) else 6)
            vals = {k:mean(s[k] for s in group) for k in list(group[0])[5:]}
            table.append(dict(arm=arm,subset=subset,n=n,**vals,
                       older=sum(s["delta_old"]>1.e-8 for s in group),
                       within=sum(s["delta_old_within"]>1.e-8 for s in group),
                       rank=sum(s["delta_auc"]>1.e-8 for s in group),
                       common=sum(s["delta_common"]>1.e-8 for s in group),
                       unsafe=sum(s["delta_new"]< -1.-1.e-8 for s in group),
                       worst=min(s["delta_new"] for s in group)))
    for name,rows in [("replication",table),("replication_pairs",details)]:
        with (out/(name+".csv")).open("w",newline="") as fp:
            w = csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    run()
