"""Post hoc checks of frozen outcomes. No candidate selection, pooling or new training."""
import csv,json,sys
from pathlib import Path
from statistics import mean
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_validation_v365.analyze import write
from matrix_balanced_v375.analyze import desc

out=here/"results"
domains=("art_painting","photo","cartoon","sketch")
models=("transformer","cnn")


def records(filename):
    with filename.open() as f:
        return list(csv.DictReader(f))


def load(directory):
    p=json.loads((directory/"plan.json").read_text())
    x={}
    for r in records(directory/"results/counts.csv"):
        k=(r["model"],r["arm"],int(r["seed"]),int(r["order"]),int(r["stage"]),r["domain"])
        assert k not in x
        x[k]=int(r["hits"]),int(r["n"])
    return p,x


def stationary(p,x):
    info=[]
    per_seed=[]
    for m in models:
        for j,ep in enumerate((1,5,10,15),1):
            ds=[]
            for s in p["seeds"]:
                row=dict(version=p["version"],model=m,epoch=ep,seed=s)
                total=0
                for d in domains:
                    a,n=x[m,"identity",s,-1,j,d]
                    b,n2=x[m,"adam",s,-1,j,d]
                    assert n==n2
                    row[d]=(a-b)*100/n
                    total+=a-b
                row["hits"]=total
                row["macro"]=mean(row[d]for d in domains)
                row["micro"]=total/8.
                ds.append(row)
            per_seed.extend(ds)
            for k in (*domains,"macro","micro","hits"):
                vals=[q[k]for q in ds]
                leave=[mean(vals[:z]+vals[z+1:])for z in range(len(vals))]
                info.append(dict(version=p["version"],model=m,epoch=ep,metric=k,
                                 **desc(vals),leave_one_min=min(leave),leave_one_max=max(leave)))
    return info,per_seed


def transitions(p,x):
    rows=[]
    effects=[]
    for m in models:
        for ctrl in ("adam","matched","sign","reset"):
            orders=range(4)if ctrl=="adam"else range(2)
            ids=[]
            for s in p["seeds"]:
                for o in orders:
                    for j,d in enumerate(p["orders"][o][:3],1):
                        def diff(t):
                            a,n=x[m,"identity",s,o,t,d]
                            b,n2=x[m,ctrl,s,o,t,d]
                            assert n==n2
                            return 100*(a-b)/n
                        first,nxt,final=diff(j),diff(j+1),diff(4)
                        ids.append(dict(model=m,control=ctrl,order=o,seed=s,position=j,domain=d,
                                        successor=p["orders"][o][j],learned=first,immediate=nxt-first,
                                        later=final-nxt,terminal=final))
            rows.extend(ids)
            for d in ("all",*domains):
                subset=[q for q in ids if d=="all"or q["domain"]==d]
                if not subset:
                    continue
                key=dict(model=m,control=ctrl,domain=d)
                for k in ("learned","immediate","later","terminal"):
                    vec=[mean(t[k]for t in subset if t["seed"]==s)for s in p["seeds"]]
                    effects.append(dict(**key,metric=k,**desc(vec)))
    return rows,effects


def main():
    p,x=load(here)
    s1,f1=stationary(p,x)
    a,b=load(here.parent/"matrix_rotation_v373")
    assert not set(p["seeds"]).intersection(a["seeds"])
    s0,f0=stationary(a,b)
    tr,eff=transitions(p,x)
    tests=records(out/"contrasts.csv")
    for m in models:
        for control in ("adam","matched","reset","sign"):
            scope="all" if control=="adam"else "other"
            correct=next(float(r["delta"])for r in tests if r["metric"]=="old"and r["group"]==scope
                         and r["control"]==control and r["model"]==m)
            u={q["metric"]:q["delta"]for q in eff if q["model"]==m and q["domain"]=="all"and q["control"]==control}
            assert abs(correct-u["terminal"])<1.e-9
            assert abs(correct-u["learned"]-u["immediate"]-u["later"])<1.e-9
        target=next(float(r["delta"]) for r in tests if r["metric"]=="ap"and r["group"]=="mixed"
                    and r["model"]==m and r["control"]=="adam")
        actual=next(q["delta"] for q in s1 if q["epoch"]==15 and q["metric"]=="macro"and q["model"]==m)
        assert abs(target-actual)<1.e-9
    checks=[r for r in tests if r["group"]=="other" and r["metric"]=="ap"and r["control"]in ("matched","reset","sign")]
    assert len(checks)==6
    checks.sort(key=lambda q:float(q["p"]))
    worst=0.
    for i,q in enumerate(checks):
        worst=max(worst,min(1.,(len(checks)-i)*float(q["p"])))
        q["holm_six_ap"]=worst
    write(out/"stationary_components.csv",s0+s1)
    write(out/"stationary_seeds.csv",f0+f1)
    write(out/"timing_components.csv",eff)
    write(out/"timing_data.csv",tr)
    write(out/"mechanism_sensitivity.csv",checks)


if __name__=="__main__":
    main()
