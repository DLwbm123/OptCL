"""Same cohorts across acquisition, one subsequent task, and the sequence endpoint."""
from statistics import mean
import csv
from analyze import out,write


def cohort(n):
    with (out/f"cells-{n}.csv").open() as f:
        cells=list(csv.DictReader(f))
    total=max(int(x["stage"]) for x in cells)
    lookup={(x["model"],int(x["arm"]),int(x["pair"]),int(x["task"]),int(x["stage"])):x for x in cells}
    runs,summary=[],[]
    keys=["acc"] if total==4 else ["acc","within","gap","newest"]
    for m,a in sorted(set(v[:2] for v in lookup)):
        for name,k in [("old",total-1),("early",total//2),("first",1)]:
            samples=[]
            for p in sorted({v[2] for v in lookup}):
                scores={}
                for label,move in [("at",0),("next",1),("end",None)]:
                    rows=[lookup[m,a,p,t,t+move if move is not None else total] for t in range(1,k+1)]
                    scores.update({key+"_"+label:mean(float(r[key]) for r in rows) for key in keys})
                for col in keys:
                    scores[col+"_direct"]=scores[col+"_next"]-scores[col+"_at"]
                    scores[col+"_later"]=scores[col+"_end"]-scores[col+"_next"]
                if "within" in keys:
                    for label in ("direct","later"):
                        assert abs(scores["acc_"+label]-scores["within_"+label]+scores["gap_"+label])<1e-6
                runs.append(dict(model=m,arm=a,cohort=name,pair=p,order=rows[0]["order"],
                                seed=rows[0]["seed"],**scores))
                samples.append(scores)
            summary.append(dict(model=m,arm=a,cohort=name,**{k:mean(v[k] for v in samples) for k in samples[0]}))
    write(n,"cohort-pairs",runs)
    write(n,"cohort",summary)


if __name__=="__main__":
    import sys
    for arg in sys.argv[1:] or sorted(p.stem.split("-")[1] for p in out.glob("check-*.json")):
        cohort(int(arg))
