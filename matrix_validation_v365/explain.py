"""Descriptive decomposition of post-acquisition changes, separate from gate tests."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean
import sys

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_validation_v365.analyze import write


def decompose(root, candidate="window"):
    out=root/"results"
    data=defaultdict(dict)
    for row in csv.DictReader((out/"counts.csv").open()):
        if row["group"]=="mixed":
            continue
        k=(row["group"],int(row["order"]),int(row["seed"]),row["arm"],row["domain"])
        assert int(row["stage"]) not in data[k]
        data[k][int(row["stage"])]=100*int(row["hits"])/int(row["n"])
    cols=("acquire","next_change","later_change","end")
    detailed=[]
    runs=defaultdict(list)
    for (g,o,s,a,d),values in data.items():
        if a==candidate:
            continue
        current=data[g,o,s,candidate,d]
        first=min(values)
        after=min(4,first+1)
        assert set(current)==set(values)==set(range(first,5))
        gap={i:current[i]-values[i] for i in values}
        numeric=dict(acquire=gap[first],next_change=gap[after]-gap[first],
                     later_change=gap[4]-gap[after],end=gap[4])
        assert abs(sum(numeric[k] for k in cols[:-1])-numeric["end"])<1e-10
        detailed.append(dict(group=g,order=o,seed=s,candidate=candidate,
                            control=a,domain=d,stage=first,**numeric))
        runs[g,o,s,a].append(numeric)
    components=[]
    for (g,o,s,a),v in runs.items():
        assert len(v)==4
        components.append(dict(group=g,order=o,seed=s,candidate=candidate,control=a,
                               **{k:mean(x[k] for x in v) for k in cols}))
    write(out/"contributions.csv",components)
    write(out/"domains.csv",detailed)
    for r in csv.DictReader((out/"seed_differences.csv").open()):
        if r["candidate"]!=candidate or r["order"] in ("both","0"):
            continue
        key=(r["group"],int(r["order"]),int(r["seed"]),r["control"])
        values=runs[key]
        for metric,col in (("ap","end"),("learn","acquire")):
            assert abs(float(r[metric])-mean(x[col] for x in values))<1e-8


if __name__=="__main__":
    decompose(here)
