"""Locate early and late losses on a fixed set of tasks, with paired order summaries."""
from collections import defaultdict
from statistics import mean
from analyze import out,save
import csv


def retention():
    rows=list(csv.DictReader((out/"tasks.csv").open()))
    by=defaultdict(dict)
    labels=("bench","method","order","seed","pair","optimizer")
    for v in rows:
        name=tuple(v[k] for k in labels)
        q=int(v["stage"]),int(v["task"])
        assert q not in by[name]
        by[name][q]=100*int(v["hits"])/int(v["total"])
        assert abs(by[name][q]-float(v["acc"]))<1.e-4
    measures=defaultdict(dict)
    streams=[]
    for key,a in by.items():
        n=max(k[0] for k in a)
        assert n in (4,5,10) and len(a)==n*(n+1)//2
        for cohort,stop in (("old",n-1),("early",n//2)):
            js=range(1,stop+1)
            start=mean(a[t,t] for t in js)
            following=mean(a[t+1,t] for t in js)
            end=mean(a[n,t] for t in js)
            m=dict(start=start,following=following,end=end,
                   first_change=following-start,later_change=end-following)
            measures[key[:-1]+(cohort,)][key[-1]]=m
            streams.append(dict(zip(labels,key),cohort=cohort,tasks=stop,**m))
    pairs=[]
    for key,scores in measures.items():
        assert set(scores)=={"FOGO","v169"}
        gap={k:v-scores["FOGO"][k] for k,v in scores["v169"].items()}
        assert abs(gap["end"]-gap["start"]-gap["first_change"]-gap["later_change"])<1e-8
        pairs.append(dict(zip(labels[:-1],key[:-1]),cohort=key[-1],**gap))
    grouped=defaultdict(list)
    for z in pairs:
        for axis in (["all","order","seed"] if z["bench"]=="PACS" else ["all"]):
            grouped[z["bench"],z["method"],z["cohort"],axis,z.get(axis,"")].append(z)
    results=[]
    for k,group in grouped.items():
        bench,method,cohort,axis,value=k
        results.append(dict(bench=bench,method=method,cohort=cohort,axis=axis,value=value,n=len(group),
                            **{m:mean(z[m] for z in group) for m in ("start","following","end","first_change","later_change")}))
    save("retention",streams)
    save("retention-paired",pairs)
    save("retention-contrasts",results)


if __name__=="__main__":
    retention()
