"""Separate retention, peak shifts and acquisition; apply the frozen confirmation rule."""
from itertools import product
from statistics import mean
import csv
import json
from analyze import root,out,read,write
from choose import selection


def table(name,n):
    with (out/f"{name}-{n}.csv").open() as f:
        return list(csv.DictReader(f))


def decide(n,a):
    pairs=table("paired",n)
    contrasts=table("contrasts",n)
    assert len(contrasts)==4 and len(pairs)==16
    curves=table("curves",n)
    checks=[]
    for model,base in product(["cnn","transformer"],[1,99]):
        same=lambda x:x["model"]==model and int(x["ref"])==base and int(x["arm"])==a
        rows=list(filter(same,pairs))
        c,=filter(same,contrasts)
        assert len(rows)==4
        def val(k):
            return float(c[k])
        def wins(k):
            return sum(float(z[k])>0 for z in rows)
        gate=dict(mean_old=val("old")>=.5,old_pairs=wins("old")>=3,terminal=val("acc")>0,
                  forgetting=val("af")<0,learn=val("learn")>=-1,last=val("last")>=-1)
        assert all(gate.values())==bool(int(c["passed"]))
        assert all(abs(mean(float(z[k]) for z in rows)-val(k))<1.1e-8 for k in ["acc","old","early","af","learn","last"])
        k=4 if n==4 else 10
        assert abs(val("acc")-((k-1)*val("old")+val("last"))/k)<2e-8
        if n==5:
            assert abs(val("old")-val("within_old")+val("gap_old"))<2e-8
        if base==1:
            state={(int(z["pair"]),int(z["arm"]),int(z["stage"])):int(z["state"])
                   for z in curves if z["model"]==model}
            matrices=(20 if model=="cnn" else 49)+int(n==4)
            for p,t in product(range(4),range(1,k+1)):
                assert state[p,a,t]-state[p,1,t]==(8*matrices*min(k-1,t) if a in (4,5) else 0)
        checks.append(dict(model=model,arm=a,ref=base,old=val("old"),old_wins=wins("old"),
                      acc=val("acc"),af=val("af"),old_peak=val("af")+val("old"),
                      early=val("early"),early_wins=wins("early"),learn=val("learn"),last=val("last"),
                      passed=int(all(gate.values())),failed=" ".join(q for q,ok in gate.items() if not ok)))
    write(n,"decision",checks)
    return sum(row["passed"] for row in checks)


def audit():
    a=selection()
    summary={}
    for n in (4,5):
        summary[str(n)]=decide(n,a)
    configs=[read(root/f"phase{n}.json") for n in range(6)]
    count=steps=stages=0
    for phase in configs:
        n=phase["id"]
        r=sum(len(s["work"]) for s in phase["slots"].values())
        assert r==len(list(out.glob(f"run-{n}-*.json")))
        count+=r
        stages+=r*(4 if n%2==0 else 10)
        steps+=r*(780 if n%2==0 else 5400)
    assert count==104 and steps==321360 and stages==728
    decision=dict(arm=a,runs=count,stages=stages,steps=steps,passed_of_four=summary,
                  all_passed=all(v==4 for v in summary.values()))
    (out/"overall.json").write_text(json.dumps(decision,indent=2)+"\n")
    print(decision)


if __name__=="__main__":
    audit()
