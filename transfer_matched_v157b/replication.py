"""Descriptive stability of common paired contrasts, separated by discovery and confirmation."""
import csv
from pathlib import Path
from statistics import mean

root=Path(__file__).resolve().parent
out=root/"results"
fields=("old","old_cross","new","avg","new_within","new_cross","check_cross","check_linear",
        "new_linear","check_loss_gain","new_loss_gain")


def collect(path):
    with (path/"paired.csv").open() as f:
        return {(r["order"],r["kind"],r["arm"]):r for r in csv.DictReader(f)}


def contrast(data,keys,group,a,b):
    t=dict(batch=group,arm=a,reference=b,n=len(keys))
    for k in fields:
        xs=[float(data[o,m,a][k])-float(data[o,m,b][k]) for o,m in keys]
        t[k]=mean(xs)
        t[k+"_larger"]=sum(x>1.e-8 for x in xs)
        t[k+"_smaller"]=sum(x< -1.e-8 for x in xs)
    return t


def save(name,table):
    with (out/(name+".csv")).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


def run():
    d=collect(root.parent/"transfer_consensus_v157/results")
    confirm=collect(out)
    assert not {k[0] for k in d}&{k[0] for k in confirm}
    data={**d,**confirm}
    assert len({r["seed"] for r in data.values()})==9
    rows=[]
    for name in ("first","repeat","independent"):
        keys=[(o,m) for (o,m,a),r in data.items() if a=="base" and r.get("cohort","independent")==name]
        assert len(keys)==9 and len(set(keys))==9
        for ref in ("base","pool","residual","consensus","maximin","fixed"):
            rows.append(contrast(data,keys,name,"worst",ref))
        rows.append(contrast(data,keys,name,"consensus","pool"))
    save("replication",rows)
    ranges=[]
    for o in sorted({k[0] for k in confirm}):
        keys=[(i,m) for (i,m,a) in confirm if a=="base" and i!=o]
        assert len(keys)==6
        for prefix in ("","matched_","half_"):
            ranges.append(contrast(data,keys,"omit_"+o,prefix+"worst",prefix+"pool"))
    save("sensitivity",ranges)


if __name__=="__main__":
    run()
