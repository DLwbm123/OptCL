"""One family across both architectures and data streams. Reads only pilot contrasts."""
import csv
from analyze import out,write,root,read


def selection():
    values={}
    for n in (2,3):
        with (out/f"contrasts-{n}.csv").open() as f:
            for row in csv.DictReader(f):
                values[n,row["model"],int(row["arm"]),int(row["ref"])]=row
    cases=[(n,m) for n in (2,3) for m in ("cnn","transformer")]
    scores=[]
    for a in (2,4,5):
        def rows(b):
            return [values[n,m,a,b] for n,m in cases]
        wins=sum(int(z["passed"]) for z in rows(1))
        native=sum(int(z["passed"]) for z in rows(0))
        gains=[float(z["old"]) for z in rows(1)]
        improved=0 if a==2 else sum(float(z["old"])>0 and float(z["acc"])>0 for z in rows(2))
        eligible=a==2 or (improved>=2 and wins+native>0)
        scores.append(dict(arm=a,eligible=int(eligible),better_than_2=improved,vs_1=wins,vs_0=native,
                           min_old=min(gains),avg_old=sum(gains)/len(gains)))
    winner=max((s for s in scores if s["eligible"]),
               key=lambda z:(z["vs_1"],z["vs_0"],z["min_old"],z["avg_old"],-z["arm"]))
    for s in scores:
        s["selected"]=int(s is winner)
    write(3,"selection",scores)
    for n in (4,5):
        path=root/f"phase{n}.json"
        if path.exists():
            assert read(path)["primary"]==winner["arm"]
    print(scores)
    return winner["arm"]


if __name__=="__main__":
    selection()
