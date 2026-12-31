"""Secondary temporal breakdown. Computed after the reference comparison was seen."""
import csv
from pathlib import Path
from statistics import mean
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_validation_v365.analyze import write

out=here/"results"


def get(file,arm):
    rows={}
    with file.open() as f:
        for r in csv.DictReader(f):
            if r["arm"]!=arm:
                continue
            key=(int(r["order"]),r["domain"],int(r["seed"]))
            k=int(r["stage"])
            assert k not in rows.setdefault(key,{})
            rows[key][k]=100*int(r["hits"])/int(r["n"])
    return rows


def early():
    with (out/"counts.csv").open()as f:
        rows=list(csv.DictReader(f))
    detailed=[]
    table=[]
    for g in ("transformer","cnn"):
        for o in (3,4,5,6):
            last=4 if o<5 else 3
            data={(int(z["seed"]),z["domain"],z["arm"]):100*int(z["hits"])/int(z["n"])
                  for z in rows if z["group"]==g and int(z["order"])==o and int(z["stage"])==last
                  and z["arm"]!="fresh_reset"}
            seeds=sorted({s for s,d,a in data})
            assert len(seeds)==5
            ctrl="none" if o<5 else "stop"
            domains=list(dict.fromkeys(d for s,d,a in data))
            for i,d in enumerate(domains):
                effects=[data[s,d,"window"]-data[s,d,ctrl]for s in seeds]
                detailed.extend(dict(group=g,order=o,seed=s,position=i+1,domain=d,delta=y)
                                for s,y in zip(seeds,effects,strict=True))
                table.append(dict(group=g,order=o,position=i+1,domain=d,delta=mean(effects),
                                  positive=sum(t>1e-10 for t in effects),negative=sum(t< -1e-10 for t in effects)))
    write(out/"positions.csv",detailed)
    write(out/"positions_summary.csv",table)


def main():
    early()
    a=get(here.parent/"matrix_validation_v365/results/counts.csv","fresh1")
    b=get(out/"counts.csv","fresh_reset")
    assert set(a)==set(b) and len(a)==40
    rows=[]
    for (o,d,s),x in a.items():
        y=b[o,d,s]
        j=min(x)
        assert set(x)==set(y)==set(range(j,5))
        rows.append(dict(order=o,domain=d,position=j,seed=s,first=x[j]-y[j],
                         after=x[j+1]-y[j+1]if j<4 else None,final=x[4]-y[4]))
    write(out/"fresh_time.csv",rows)
    result=[]
    for o in (2,3):
        for j in range(1,5):
            rs=[r for r in rows if r["order"]==o and r["position"]==j]
            assert len(rs)==5
            result.append(dict(order=o,position=j,domain=rs[0]["domain"],
                    **{k:mean(r[k]for r in rs) if rs[0][k] is not None else None
                       for k in ("first","after","final")}))
    write(out/"fresh_time_summary.csv",result)


if __name__=="__main__":
    main()
