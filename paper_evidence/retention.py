"""Post-hoc identification from task diagonals and terminal class counts alone."""
import csv
import json
from itertools import product
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=HERE/"shuffled"
PRIMARY=ROOT/"cifar100_official_v56"/"results"
COMBO=ROOT/"cifar100_combinations_v102"/"results"
ADDED=ROOT/"cifar100_combinations_v103"/"results"
ARMS={"OptCL":"dual","Adam":"adam","Muon":"muon","FOGO":"fogo"}
read=lambda p:json.loads(p.read_text())


def shared_lower(x,y,f,g,n):
    """For the initially common hits, minimize signed final hits of X minus Y.

    x,y are initial task totals. f,g are final per-class totals, n is class size.
    The final intersection is unrestricted within each true class.
    """
    assert len(f)==len(g) and all(0<=v<=n for col in (f,g) for v in col)
    size=n*len(f)
    assert 0<=x<=size and 0<=y<=size
    small=max(0,x+y-size)
    large=min(x,y)
    neg=sum(min(n-a,b) for a,b in zip(f,g))
    return max(-large,-neg,small+sum(f)-sum(g)-size)


def endpoints(x,y,f,g,n):
    lower=shared_lower(x,y,f,g,n)
    upper=-shared_lower(y,x,g,f,n)
    assert lower<=upper
    return lower,upper


def exhaustive():
    # Every possible pair of initial and terminal hit sets in a two-class task.
    rows={}
    for x,y,f,g in product(range(16),repeat=4):
        def by_class(z):
            return ((z&3).bit_count(),(z>>2).bit_count())
        k=(x.bit_count(),y.bit_count(),by_class(f),by_class(g))
        d=(x&y&f).bit_count()-(x&y&g).bit_count()
        lo,hi=rows.get(k,(d,d))
        rows[k]=(min(lo,d),max(hi,d))
    assert len(rows)==2025
    for k,extrema in rows.items():
        assert endpoints(*k,2)==extrema
    print("verified",len(rows),"small count profiles")


def targets():
    primary=read(PRIMARY/"lock.json")["cohorts"]["shuffled"]["pairs"]
    original,supplement=[read(d/"lock.json") for d in (COMBO,ADDED)]
    assert all(original[k]==supplement[k] for k in ("orders","seeds","train","test"))
    assert len(primary)==12 and len({o for o,s in primary})==12
    for order,seed in primary:
        yield "Base","",order,seed
    for label,tag in (("EWC","ewc-"),("DER++","der-")):
        for order,seed in product(original["orders"],original["seeds"]):
            yield label,tag,order,seed


def observations(tag,order,seed):
    by={}
    classes=None
    for name,arm in ARMS.items():
        if tag:
            root=ADDED if arm=="adam" else COMBO
            p=root/f"{order}-{seed}-{tag}{arm}.json"
        else:
            p=PRIMARY/f"{seed}-{arm}.json"
        rec=read(p)
        assert (rec["order"],rec["seed"],rec["arm"],rec["split"])==(order,seed,tag+arm,"official")
        assert rec["eval_per_task"]==1000 and len(rec["stages"])==10
        classes=classes or rec["classes"]
        assert classes==rec["classes"] and sorted(sum(classes,[]))==list(range(100))
        for head in ("raw","within"):
            a=rec["matrices"][head]
            audit=rec["audit"][head]
            assert audit["class_size"]==100 and len(audit["correct"])==100
            assert [len(r) for r in a]==list(range(1,11))
            for t,labels in enumerate(classes):
                assert len(labels)==10
                c=tuple(audit["correct"][i] for i in labels)
                hits=round(10*a[t][t]["seen"])
                assert abs(hits-10*a[t][t]["seen"])<1.e-7
                assert abs(sum(c)-10*a[-1][t]["seen"])<1.e-7
                by[head,t,name]=(hits,c)
    return by


def table():
    for setting,tag,order,seed in targets():
        obs=observations(tag,order,seed)
        for head in ("raw","within"):
            for ref in ("Adam","Muon","FOGO"):
                cells=[]
                for t in range(9):
                    x,f=obs[head,t,"OptCL"]
                    y,g=obs[head,t,ref]
                    lo,hi=endpoints(x,y,f,g,100)
                    assert lo>=sum(f)-sum(g)+x+y-2000
                    cells.append(dict(opt_first=x,other_first=y,opt_final=sum(f),other_final=sum(g),
                         opt_kept_min=max(0,x+sum(f)-1000),opt_kept_max=min(x,sum(f)),
                         other_kept_min=max(0,y+sum(g)-1000),other_kept_max=min(y,sum(g)),
                         shared_min=max(0,x+y-1000),shared_max=min(x,y),
                         difference_min=lo,difference_max=hi))
                yield dict(setting=setting,head=head,reference=ref,order=order,seed=seed,
                           denominator=9000,**{k:sum(z[k] for z in cells) for k in cells[0]})


def summary(rows):
    for setting,head,ref in product(("Base","EWC","DER++"),("raw","within"),("Adam","Muon","FOGO")):
        batch=[r for r in rows if (r["setting"],r["head"],r["reference"])==(setting,head,ref)]
        assert len(batch)==(12 if setting=="Base" else 6)
        def fraction(k):
            return mean(100*r[k]/r["denominator"] for r in batch)
        yield dict(setting=setting,head=head,reference=ref,pairs=len(batch),
            guaranteed_positive=sum(r["difference_min"]>0 for r in batch),
            guaranteed_negative=sum(r["difference_max"]<0 for r in batch),
            first_gap_pp=fraction("opt_first")-fraction("other_first"),
            final_gap_pp=fraction("opt_final")-fraction("other_final"),
            **{k+"_pp":fraction(k) for k in ("shared_min","shared_max","difference_min","difference_max")},
            **{f"{name}_retention_{side}_pct":mean(100*r[f"{name}_kept_{side}"]/r[f"{name}_first"]
              for r in batch) for name,side in product(("opt","other"),("min","max"))})


def write(p,rows):
    with p.open("w",newline="") as out:
        w=csv.DictWriter(out,fieldnames=rows[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    exhaustive()
    rows=list(table())
    aggregates=list(summary(rows))
    assert len(rows)==144 and len(aggregates)==18
    write(OUT/"retention_pairs.csv",rows)
    write(OUT/"retention_summary.csv",aggregates)
    for r in aggregates:
        print(r["setting"],r["head"],r["reference"],r["guaranteed_positive"],
              *(f"{r[k]:.2f}" for k in r if k.endswith(("_pp","_pct"))))
