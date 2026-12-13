"""Secondary descriptive audit of trade-offs in three disjoint development batches."""
from pathlib import Path
import csv
from statistics import mean

root=Path(__file__).resolve().parent


def describe(batch,subset,arm):
    rows=[r for r in subset if r["arm"]==arm]
    xs=[float(r["delta_old"]) for r in rows]
    ys=[float(r["delta_new"]) for r in rows]
    gains=[(x+y)*.5 for x,y in zip(xs,ys)]
    scores={(r["order"],r["kind"]):float(r["delta_avg"]) for r in subset if r["arm"]=="maximin"}
    contrast=[v-scores[r["order"],r["kind"]] for r,v in zip(rows,gains)]
    assert all(abs(v-float(r["delta_avg"]))<1.e-7 for v,r in zip(gains,rows))
    eps=1.e-8
    return dict(batch=batch,arm=arm,streams=len(rows),old=mean(xs),new=mean(ys),avg=mean(gains),
        old_within=mean(float(r["delta_old_within"]) for r in rows),
        new_within=mean(float(r["delta_new_within"]) for r in rows),
        balanced_positive=sum(v>eps for v in gains),
        both_positive=sum(min(x,y)>eps for x,y in zip(xs,ys)),
        neither_negative=sum(min(x,y)>=-eps for x,y in zip(xs,ys)),
        worst_old=min(xs),worst_new=min(ys),worst_avg=min(gains),
        vs_maximin=mean(contrast),higher=sum(v>eps for v in contrast),
        equal=sum(abs(v)<=eps for v in contrast),lower=sum(v< -eps for v in contrast))


def main():
    merged,table=[],[]
    for folder,extra in (("transfer_cone_v154",[]),("transfer_memory_v155",["memory"]),
                          (root.name,["residual"])):
        with (root.parent/folder/"results/paired.csv").open() as fp:
            batch=[r for r in csv.DictReader(fp) if r.get("offline","False")=="False"]
        for arm in ["fixed","maximin"]+extra:
            entry=describe(folder.split("_")[-1],batch,arm)
            assert entry["streams"]==9
            table.append(entry)
        merged.extend(batch)
    assert len({r["order"] for r in merged})==len({r["seed"] for r in merged})==9
    for arm in ("fixed","maximin"):
        table.append(describe("common",merged,arm))
    with (root/"results/across.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


if __name__=="__main__":
    main()
