"""Descriptive replications across v141–v147. Never select an arm by score."""
from pathlib import Path
from statistics import mean,stdev
import csv

here=Path(__file__).resolve().parent
root=here.parent
# Each line forms a separate estimate, not an independent test against other lines.
groups={
    "step_prefix":[("transfer_state_v141","111"),("transfer_feedback_v142","live")],
    "teacher_full":[("transfer_transport_v144","teacher"),("transfer_release_v146","full")],
    "radial_full":[("transfer_transport_v144","joint"),("transfer_history_v147","radial")],
}


def read(folder,arm):
    f="outcomes.csv" if arm in ("111","live") else "paired.csv"
    with (root/folder/"results"/f).open() as stream:
        rs=[r for r in csv.DictReader(stream) if r["arm"]==arm and r.get("lag","end")=="end"]
    assert len(rs)==9
    return rs


def combine(versions):
    rows=[r for folder,arm in versions for r in read(folder,arm)]
    assert len(set((r["order"],r["seed"],r["kind"]) for r in rows))==18
    ids=sorted(set((r["order"],r["seed"]) for r in rows))
    assert len(ids)==6
    for k in ("all","cnn","transformer","language"):
        selected=[r for r in rows if k=="all" or r["kind"]==k]
        assert len(selected)==(18 if k=="all" else 6)
        units=[]
        for pair in ids:
            rs=[r for r in selected if (r["order"],r["seed"])==pair]
            old,new=[mean(float(r[key]) for r in rs) for key in ("delta_old","delta_new")]
            units.append((old,new,(old+new)/2))
        points=[]
        for idx in range(3):
            series=[u[idx] for u in units]
            points.extend((mean(series),stdev(series)))
        yield dict(kind=k,n=len(selected),groups=len(ids),
             **dict(zip(("old","old_sd","new","new_sd","avg","avg_sd"),points)),
             old_wins=sum(float(r["delta_old"])>0 for r in selected),
             both=sum(float(r["delta_old"])>0 and float(r["delta_new"])>=0 for r in selected),
             unsafe=sum(float(r["delta_new"])<-1.-1.e-9 for r in selected),
             worst_new=min(float(r["delta_new"]) for r in selected))


if __name__=="__main__":
    summary=[dict(rule=name,**r) for name,versions in groups.items() for r in combine(versions)]
    with (here/"dynamics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(summary)
    for row in summary:
        print(*[round(x,3) if isinstance(x,float) else x for x in row.values()])
