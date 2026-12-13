"""Post hoc replication summary of the same early-rotation arm from two studies."""
from pathlib import Path
from statistics import mean,stdev
import csv


def rows():
    for version,root,name in [(141,"../transfer_state_v141","111"),(142,".","live")]:
        with (Path(root)/"results/outcomes.csv").open() as f:
            for r in csv.DictReader(f):
                if r["arm"]==name:
                    yield dict(version=version,**{k:r[k] for k in ("order","seed","kind","lag")},
                         **{k:float(r[k]) for k in ("old","new","delta_old","delta_new","delta_within","delta_new_within")})


def summarize(data):
    for lag in ("0","15","end"):
        for kind in ("all","cnn","transformer","language"):
            rs=[r for r in data if r["lag"]==lag and kind in ("all",r["kind"])]
            keys=sorted(set((x["order"],x["seed"]) for x in rs))
            assert len(keys)==6 and len(rs)==(18 if kind=="all" else 6)
            s=dict(lag=lag,kind=kind,streams=len(rs),units=len(keys))
            for k in ("delta_old","delta_new","delta_within","delta_new_within"):
                units=[mean(x[k] for x in rs if (x["order"],x["seed"])==key) for key in keys]
                s[k]=mean(units)
                s[k+"_sd"]=stdev(units)
            s.update(old_wins=sum(r["delta_old"]>0 for r in rs),
                     both=sum(r["delta_old"]>0 and r["delta_new"]>=0 for r in rs),
                     new_below_minus_one=sum(r["delta_new"]<-1.-1.e-8 for r in rs),
                     worst_new=min(r["delta_new"] for r in rs))
            yield s


if __name__=="__main__":
    data=list(rows())
    assert len(data)==54
    for f,rs in [("release",data),("combined",list(summarize(data)))]:
        with open("results/"+f+".csv","w",newline="") as out:
            w=csv.DictWriter(out,fieldnames=list(rs[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rs)
            if f=="combined":
                for r in rs:
                    if r["kind"]=="all" or r["lag"]=="end":
                        print(" ".join(f"{v:.2f}" if isinstance(v,float) else str(v) for v in r.values()))
