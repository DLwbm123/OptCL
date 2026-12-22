"""Post-hoc aggregate geometry on the fourteen published development pairs."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

here=Path(__file__).resolve().parent
root=here.parent


def summarize(path,setting):
    r=json.loads((root/path).read_text())
    checks=[s["checks"] for s in r["stages"][1:]]
    fresh=setting=="current_only"
    for c in checks:
        assert c["totals"]["count"]==c["steps"]*c["blocks"]
        assert c["totals"]["history"]==c["steps"]*(c["blocks"]-int(fresh))
        assert len(c.get("dual",[]))==int(fresh)
    def total(k):
        return sum(c["totals"][k] for c in checks)
    p2,d2,r2=map(total,("proposed_sq","motion_sq","removed_sq"))
    assert min(p2,d2,r2)>0 and total("proposed_work")>0
    cosine=(p2+d2-r2)/(2*math.sqrt(p2*d2))
    assert abs(cosine)<1.00001
    data=dict(matrices_steps=int(total("count")),proposed_sq=p2,written_sq=d2,removed_sq=r2,
              rel_norm=math.sqrt(d2/p2),rel_work=total("work")/total("proposed_work"),
              cosine=cosine,angle=math.degrees(math.acos(min(1.,max(-1.,cosine)))),
              corrected=total("active_correction")/total("count"),
              relative_change=None,ref_movement=None,ref_work=None,gate=None,
              upper_old_sq=None,min_fresh_fraction=None)
    if fresh:
        budget=0.
        def dual(c,k):
            return c["dual"][0][c["dual_columns"].index(k)]
        def aggregate(k):
            return sum(dual(c,k) for c in checks)
        for c in checks:
            index=int(dual(c,"index"))
            cols=c["prior_columns"]
            row=c["prior_stats"][index]
            assert cols[:4]==["rows","cols","score","scale"]
            assert int(row[0])==10 and int(row[1]) in (192,512)
            # No learning-rate schedule on these streams. Verify the nominal
            # energy against the saved sum of squared radii and unscaled sizes.
            terms=c["prior_stats"]
            expected=sum(t[0]*t[1] for t in terms)*(.00035**2*c["steps"])
            assert abs(c["totals"]["radius_sq"]/expected-1)<1.e-4
            budget+=sum(t[0]*t[1]*t[3]**2 for i,t in enumerate(terms) if i!=index)*(.00035**2*c["steps"])
        data.update(ref_movement=math.sqrt(aggregate("change_sq")/d2),
                    ref_work=aggregate("work")/total("work"),
                    gate=aggregate("gate")/sum(c["steps"] for c in checks),
                    upper_old_sq=budget,min_fresh_fraction=1-budget/d2)
    elif checks[0].get("matching",{}).get("matched",0):
        assert all(c["matching"]["matched"]==c["totals"]["count"] for c in checks)
        data["relative_change"]=math.sqrt(sum(c["matching"]["change_sq"] for c in checks)/d2)
    return data


def main():
    rows=[]
    with (here/"fixed_streams.csv").open() as f:
        for r in csv.DictReader(f):
            if r["row_bound"]!="0" or r["paired"]!="1":
                continue
            tag={k:r[k] for k in ("setting","model","seed","order","record")}
            rows.append(dict(type="A",**tag,**summarize(r["record"],r["setting"])))
    assert len(rows)==14
    extras=[(230,1,"none"),(243,0,"both"),(243,2,"both")]
    for v,i,key in extras:
        path=next(root.glob(f"*_v{v}/results/run-{i}.json")).relative_to(root)
        data=json.loads((root/path).read_text())
        assert data["rule"]==key
        rows.append(dict(type=key,setting="external_DER++",model="cnn",seed=data["job"][3],
                         order="fixed",record=str(path),**summarize(path,"external_DER++")))
    with (here/"motion.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k:round(v,9) if isinstance(v,float) else v for k,v in r.items()})
    keys=("rel_norm","rel_work","angle","corrected","relative_change","ref_movement",
          "ref_work","gate","min_fresh_fraction")
    for tag in sorted({(r["setting"],r["model"],r["type"]) for r in rows}):
        subset=[r for r in rows if tag==(r["setting"],r["model"],r["type"])]
        print(tag,len(subset),{k:round(mean(r[k] for r in subset),7) for k in keys if subset[0][k] is not None})


if __name__=="__main__":
    main()
