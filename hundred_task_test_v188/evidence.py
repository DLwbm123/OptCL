"""Separate initial acquisition, one-switch change, and subsequent change."""
from pathlib import Path
import csv
import sys
from statistics import mean

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"matrix_channel_response_v184"))
from switch import phases
from metrics import save, read


def decompose():
    results,per_group,checks = [],[],[]
    for folder,method,n in [(here.parent/"cifar_transfer_v180","rms",5),(here,"reset",10)]:
        out = folder/"results"
        data = list(csv.DictReader((out/"cells.csv").open()))
        tagged = list(csv.DictReader((out/"runs.csv").open()))
        for r in tagged:
            key,seed = r["role"],r["seed"]
            grid = {(int(z["stage"]),int(z["task"])):float(z["accuracy"]) for z in data
                    if z["role"]==key and z["seed"]==seed}
            y = phases(grid)
            assert abs(y["ap"]-float(r["ap"]))<1e-5 and abs(y["learn"]-float(r["learn"]))<1e-5
            results.append(dict(benchmark=r["benchmark"],role=key,seed=seed,ap=y["ap"],learn=y["learn"],
                    next_contribution=(n-1)*y["first_switch"]/n,later_contribution=(n-1)*y["later"]/n,
                    old_after_one=y["old_after_one"],old_end=float(r["old"]),steps=int(r["steps"])))
            if method=="reset" and key==method:
                run = read(out/("run-"+r["row"]+".json"))
                for s in run["stages"][1:]:
                    for k,z in enumerate(s["constraints"]):
                        checks.append(dict(seed=seed,stage=s["stage"],matrix=k,
                              response=z["total_response"],limited_change=z["local"],
                              bound=z["bound"],fraction=z["local"]/z["bound"],
                              selected_step=s["selected_step"],steps=s["steps"],
                              violation=s["checks"]["violation"],active=s["checks"]["active"]))
        for i in range(1,n+1):
            for key in ("FOGO",method):
                def avg(stage):
                    z=[float(v["accuracy"]) for v in data if v["role"]==key and
                         int(v["stage"])==stage and int(v["task"])==i]
                    assert len(z)==(5 if n==5 else 4)
                    return mean(z)
                per_group.append(dict(benchmark=data[0]["benchmark"],role=key,task=i,
                                 first=avg(i),next=avg(i+1) if i<n else "",end=avg(n)))
    assert len(results)==18 and len(per_group)==30 and len(checks)==180
    save(here/"results","both-phases",results)
    save(here/"results","both-groups",per_group)
    save(here/"results","bounds",checks)
    print("bounds",len(checks),max(r["fraction"] for r in checks),min(r["violation"] for r in checks))
    for n,name in ((5,"rms"),(10,"reset")):
        for role in ("FOGO",name):
            rows=[r for r in results if r["role"]==role and ("CIFAR-10 " in r["benchmark"])==(n==5)]
            print(name,role,[round(mean(r[k] for r in rows),5) for k in list(rows[0])[3:]])


if __name__=="__main__":
    decompose()
