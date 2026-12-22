"""Compare the same training streams, preserving retention and acquisition separately."""
from pathlib import Path
from math import isclose
from itertools import groupby
import csv
import json
import sys

here = Path(__file__).resolve().parent
root = here.parent
sys.path.insert(0, str(root))
from matrix_domains_v245.analyze import score as domain_score


def read(path):
    with path.open(newline="",encoding="utf-8") as f:
        yield from csv.DictReader(f)


def read_results():
    ten = root/"matrix_trajectory_v228/cases/control/results/summary.csv"
    for r in read(ten):
        v,tag = r["rule"].split("_")
        if int(v[1:]) in (220,227,228):
            yield ten, int(v[1:]), tag, dict(r,seed="73621")
    nextseed = root/"class_replay_pair_v220/results/runs.csv"
    for r in read(nextseed):
        if (r["setting"],r["rule"],r["seed"])==("paper","reference","73622"):
            yield nextseed,220,"FOGO",r
    transfer = root/"matrix_direction_attribution_v217/results/runs.csv"
    for r in read(transfer):
        if r["role"] in ("reference","restore"):
            yield transfer,217,("FOGO" if r["role"]=="reference" else "restore"),r
    domains,hundred = set(),set()
    for v in CASES:
        folder, = root.glob(f"matrix_*_v{v}")
        path = folder/"results"/"scores.csv"
        plan = json.loads((folder/"plan.json").read_text())
        rows = list(read(path))
        assert len(rows)==len(plan["jobs"])
        for i,r in enumerate(rows):
            assert int(r["row"])==i and r["rule"]==plan["rules"][i]
            tr = "model" in r
            domain = plan["reference"] == 210
            if plan["reference"]==221:
                assert plan["tasks"]==10 and not tr
                r["hundred"] = True
                seed = int(r["seed"])
                if seed not in hundred and seed in (83101,83102):
                    hundred.add(seed)
                    archive = root/"matrix_trajectory_v226/results/runs.csv"
                    for old in read(archive):
                        if int(old["seed"])!=seed:
                            continue
                        name = old["rule"]
                        source = 221 if name in ("reference","rms") else (225 if name=="double" else 226)
                        yield archive,source,"FOGO" if name=="reference" else name,dict(old,hundred=True)
            elif domain:
                _,m,j,order,seed = plan["jobs"][i]
                assert (r["model"],int(r["order"]))==(plan["models"][m],order)
                r["domain"] = True
                if (m,j) not in domains:
                    domains.add((m,j))
                    controls = [(169, "FOGO", root/"transfer_matrix_v169/results"/f"run-4-{m}-{j}-99.json"),
                                (210, "v209", root/"matrix_dual_transfer_v210/results"/f"run-{2*j+m}.json")]
                    for number,name,record in controls:
                        old = json.loads(record.read_text())
                        assert (old["model"],old["order"],old["seed"])==(r["model"],order,seed)
                        yield record,number,name,dict(model=r["model"],order=str(order),seed=seed,
                                                     domain=True,**domain_score(old))
            else:
                assert plan["reference"]==(217 if tr else 220)
            assert int(r["seed"])==plan["jobs"][i][-1 if tr else 3]
            yield path,v,r["rule"],r


def table():
    for path,v,tag,r in read_results():
        tr = "model" in r
        domain = r.get("domain",False)
        hundred = r.get("hundred",False)
        tasks = 4 if domain else (10 if tr or hundred else 5)
        protocol = "PACS" if domain else ("current_only" if tr else "external_DER++")
        x = dict(setting="external_DER++_100" if hundred else protocol,
                 model=r.get("model","cnn"),order=r.get("order","seeded" if hundred else "fixed"),
                 seed=int(r["seed"]),version=v,rule=tag)
        for k in ("ap","old","af","learn","last"):
            x[k] = float(r[k] if k in r else r[k.upper()])
        assert isclose(x["ap"]*tasks,x["old"]*(tasks-1)+x["last"],abs_tol=1.e-5)
        x["old_initial"] = (tasks*x["learn"]-x["last"])/(tasks-1)
        x["old_drop"] = x["old_initial"]-x["old"]
        if "loss" in r or "end_loss" in r:
            assert isclose(x["old_drop"],float(r.get("loss",r.get("end_loss"))),abs_tol=1.e-5)
        if "within_old" in r or "within" in r:
            x["within"] = float(r.get("within_old",r.get("within")))
            x["cross"] = float(r.get("gap_old",r.get("cross")))
            assert isclose(x["within"]-x["cross"],x["old"],abs_tol=1.e-5)
        if hundred:
            x["pred_last"] = float(r["pred_last"])
            x["full"] = float(r["full"])
        x["source"] = path.relative_to(root).as_posix()
        x["diagnostic_only"] = int(v in NUMERICAL_FAILURES)
        x["row"] = r.get("row","")
        yield x


def save(path,data):
    with path.open("w",newline="",encoding="utf-8") as f:
        fields = list(dict.fromkeys(k for row in data for k in row))
        writer = csv.DictWriter(f,fields,lineterminator="\n")
        writer.writeheader()
        for r in data:
            writer.writerow({k:round(v,6) if isinstance(v,float) else v for k,v in r.items()})


def compare():
    def cohort(x):
        return (x["setting"],x["model"],x["order"],x["seed"])
    rows,diffs = [],[]
    for key,group in groupby(sorted(table(),key=cohort),key=cohort):
        data = list(group)
        bases = [x for x in data if (x["rule"] in ("FOGO","restore","v209")
                 and x["version"] in (169,210,217,220,221))
                 or (x["rule"]=="path" and x["version"]==226)]
        for x in data:
            rows.append(x)
            for b in bases:
                if x is b:
                    continue
                d = {k:x[k] for k in ("setting","model","order","seed","version","rule")}
                d["against"] = b["rule"]
                d["diagnostic_only"] = x["diagnostic_only"]
                for k in ("ap","old","af","learn","last","old_initial","old_drop","within","cross","pred_last","full"):
                    if k in b and k in x:
                        d[k] = x[k]-b[k]
                assert isclose(d["old_initial"]-d["old_drop"],d["old"],abs_tol=1.e-5)
                diffs.append(d)
        print(*key,len(data),"records")
    save(here/"runs.csv",rows)
    save(here/"paired.csv",diffs)
    bound(rows)
    transitions(rows)
    destinations(rows)


def destinations(rows):
    """Partition final accuracy by error type. Two distinct scopes of group errors."""
    data=[]
    for x in rows:
        if x["version"] not in CASES or x["setting"]=="PACS":
            continue
        folder=(root/x["source"]).parent
        last=json.loads((folder/("run-"+str(x["row"])+".json")).read_text())["stages"][-1]
        n=len(last.get("grid",last.get("groups",[])))
        assert n in (5,10)
        counts=dict(total=0,hits=0,other=0,earlier=0,later=0,later_last=0,last_to_old=0)
        for j in range(n):
            if "grid" in last:
                r=last["grid"][j]
                size,hits=r["n"],r["hits"]
                if "predicted" in r:
                    pred=r["predicted"]
                    assert sum(pred)==size and pred[j]>=hits
                    scope="all"
                    other=pred[j]-hits
                else:
                    pred=r["lost_to"]
                    assert pred[j]==0 and sum(pred)==r["cross"]==r["within"]-hits
                    scope="within_correct"
                    other=size-r["within"]
            else:
                pred=last["groups"][j]
                size,hits=last["total"][j],last["hits"][j]
                assert sum(pred)==size and pred[j]>=hits
                scope="all"
                other=pred[j]-hits
            assert len(pred)==n
            counts["total"]+=size
            counts["hits"]+=hits
            counts["other"]+=other
            counts["earlier"]+=sum(pred[:j])
            counts["later"]+=sum(pred[j+1:])
            if j<n-1:
                counts["later_last"]+=pred[-1]
            else:
                counts["last_to_old"]+=sum(pred[:-1])
                counts["last_hits"]=hits
                counts["last_other"]=other
        assert counts["total"]==sum(counts[k] for k in ("hits","other","earlier","later"))
        assert isclose(counts["hits"]*100/counts["total"],x["ap"],abs_tol=1.e-5)
        tag={k:x[k] for k in ("setting","model","order","seed","version","rule","row","diagnostic_only")}
        d=dict(**tag,scope=scope,**counts)
        if scope=="all":
            pred_rows = [r["predicted"] for r in last["grid"]] if "grid" in last else last["groups"]
            d["predicted_last"]=sum(p[-1] for p in pred_rows)
            if "pred_last" in x:
                n_old=counts["total"]-last["grid"][-1]["n"]
                assert isclose(100*counts["later_last"]/n_old,x["pred_last"],abs_tol=1.e-5)
            assert d["predicted_last"]==d["later_last"]+d["last_hits"]+d["last_other"]
        data.append(d)
    save(here/"destinations.csv",data)


def transitions(rows):
    """Decompose the drop for the very same old tasks, not consecutive group averages."""
    detail,totals = [],[]
    for x in rows:
        if x["version"] not in CASES or x["row"]=="":
            continue
        folder = (root/x["source"]).parent
        raw = json.loads((folder/("run-"+str(x["row"])+".json")).read_text())
        stages = raw["stages"]
        n = len(stages)
        assert n in (4,5,10)
        tag = {k:x[k] for k in ("setting","model","order","seed","version","rule","row")}
        current = []
        for j in range(n-1):
            values = {}
            sizes = []
            for key,t in (("entry",j),("next",j+1),("end",n-1)):
                s = stages[t]
                if "grid" in s:
                    r = s["grid"][j]
                    assert r["task"]==j+1
                    h,w,size = r["hits"],r["within"],r["n"]
                else:
                    h,size = s["hits"][j],s["total"][j]
                    w = s["within"][j] if "within" in s else None
                assert 0<=h<=size
                sizes.append(size)
                values[key] = 100*h/size
                if w is not None:
                    assert h<=w<=size
                    values[key+"_within"] = 100*w/size
            assert min(sizes)==max(sizes)>0
            for start,end,key in (("entry","next","immediate"),("next","end","later")):
                values[key] = values[start]-values[end]
                if start+"_within" in values:
                    a = values[start+"_within"]-values[end+"_within"]
                    values[key+"_within"] = a
                    values[key+"_cross"] = values[key]-a
            current.append(values)
            detail.append(dict(**tag,group=j+1,remaining=n-j-1,**values))
        assert len(current)==n-1
        avg = {k:sum(d[k] for d in current)/len(current) for k in current[0]}
        assert isclose(x["old_initial"],avg["entry"],abs_tol=1.e-5)
        assert isclose(x["old"],avg["end"],abs_tol=1.e-5)
        assert isclose(x["old_drop"],avg["immediate"]+avg["later"],abs_tol=1.e-5)
        totals.append(dict(**tag,old_tasks=n-1,**avg))
    save(here/"transition_groups.csv",detail)
    save(here/"transitions.csv",totals)


def bound(rows):
    """Maximum possible class hits at the observed group prediction counts."""
    data = []
    for x in rows:
        if x["setting"]!="current_only" or x["row"]=="":
            continue
        folder = (root/x["source"]).parent
        final = json.loads((folder/("run-"+str(x["row"])+".json")).read_text())["stages"][-1]
        selected = [sum(col) for col in zip(*final["groups"],strict=True)]
        assert sum(selected)==sum(final["total"])
        for group,(p,w,h,n) in enumerate(zip(selected,final["within"],final["hits"],final["total"],strict=True),1):
            cap = min(p,w)
            assert h<=cap<=w<=n
            d = {k:x[k] for k in ("model","order","seed","version","rule","row")}
            data.append(dict(**d,group=group,total=n,group_predictions=p,within=w,hits=h,
                             cross=w-h,count_deficit=w-cap,residual=cap-h))
    save(here/"counts.csv",data)


# Tables include failed numerical checks for transparent reporting.
NUMERICAL_FAILURES = (277,)
# Only closed development experiments are included.
CASES = (229,230,231,232,233,234,235,236,237,238,239,240,241,242,243,244,245,246,247,248,252,254,255,256,257,259,260,261,262,264,265,266,267,268,271,272,273,274,276,277,279,280,282,283,284,285,286,288,289,290,291,293,294,295,296,298,299,300,301,302,303,306,307,312,313,314,315,316,317,318,319,323,325)

if __name__=="__main__":
    compare()
