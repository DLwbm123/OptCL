"""Only finished trajectories. Attribute final scores to first learning and later drops."""
from pathlib import Path
from statistics import mean
import sys
import json

here=Path(__file__).resolve().parent
out=here/"results"
ref=here.parent/"hundred_development_v181"
prev=here.parent/"matrix_dual_hundred_v211"
sys.path[:0]=[str(prev),str(here.parent/"cifar_transfer_v180")]
from history import breakdown
from metrics import save


def load(p,k):
    return json.loads((p/"results"/f"run-{k}.json").read_text())


def run():
    assert (out/"decision.json").exists()
    records,curves,average=[],[],[]
    roles=("FOGO","uniform","v209","passive","active")
    for j in range(2):
        data=[load(ref,4+2*j),load(ref,5+2*j),load(prev,2+j),load(here,2*j),load(here,2*j+1)]
        for k,(name,r) in enumerate(zip(roles,data,strict=True)):
            assert r["job"]==[3,3,0,83101+j,int(k>0)] and r["info"]==data[0]["info"]
            assert r["rule"]==("reference","rms","full","passive","active")[k]
            if k:
                assert r["stages"][0]["all"]==data[1]["stages"][0]["all"]
            row=breakdown(r)
            assert row["steps"]==18000
            y=[s["all"] for s in r["stages"]]
            old5=100*mean(y[-1][:5])
            middle=100*mean(y[-1][5:9])
            assert abs(.5*old5+.4*middle+.1*row["last"]-row["ap"])<1.e-6
            by_age=[100*mean(y[t][t-d] for t in range(d,10)) for d in range(10)]
            tag=dict(role=name,seed=r["job"][3])
            records.append(dict(**tag,**row,early=old5,middle=middle))
            for d,v in enumerate(by_age):
                curves.append(dict(**tag,elapsed_tasks=d,observations=10-d,accuracy=v))
    for name in roles:
        group=[r for r in records if r["role"]==name]
        assert len(group)==2
        row={k:mean(r[k] for r in group) for k in group[0] if k not in ("role","seed")}
        average.append(dict(role=name,**row))
        print(name,*[round(row[q],3) for q in ("learn","switch_loss","later_loss","ap","early","middle","last")])
    save(out,"retention-runs",records)
    save(out,"retention",average)
    save(out,"by-age",curves)


if __name__=="__main__":
    run()
