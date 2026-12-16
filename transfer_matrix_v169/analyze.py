"""Recompute all point estimates from per-stage integer counts. No model or images needed."""
from pathlib import Path
import csv
from itertools import product
import math
import json
from statistics import mean,stdev

root=Path(__file__).resolve().parent
out=root/"results"
read=lambda p:json.loads(p.read_text())
cfg=read(root/"lock.json")
order=["photo","sketch","art_painting","cartoon"]
sizes={k:dict(zip(order,v)) for k,v in dict(cal=[135,316,163,189],decision=[135,313,164,188],
                                           steps=[135,300,165,180]).items()}
common="acc af old early first learn last aaa".split()
extra="within_old gap_old within_early gap_early within_last gap_last group_old newest_old".split()


def write(n,name,rows):
    if not rows:
        return
    keys=dict.fromkeys(k for r in rows for k in r)
    with (out/f"{name}-{n}.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(keys),lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k:round(v,8) if isinstance(v,float) else v for k,v in row.items()})


def load(n):
    phase=read(root/f"phase{n}.json")
    fixed=phase["data"]=="domains"
    assert phase["id"]==n and phase["frozen"]
    ids=list(map(int,phase["arms"]))
    tasks=4 if fixed else 10
    planned=[(tuple(job),s["gpu"]) for s in phase["slots"].values() for job in s["work"]]
    wanted=set(product([0,1],range(len(phase["pairs"])),ids))
    assert len(planned)==len(wanted) and {j for j,g in planned}==wanted
    if n>=4:
        assert set(map(tuple,phase["pairs"]))==set(product([2,3] if fixed else [6451,6452],[494101,494102]))
        assert phase["split"]==("decision" if fixed else "development") and 99 in ids
    check=read(out/f"check-{n}.json")
    assert check["gate"]=="pass" and check["planned"]==len(planned) and not check["image_access"]
    assert len(list(out.glob(f"run-{n}-*.json")))==len(planned)
    for (m,p,a),gpu in sorted(planned):
        row=read(out/f"run-{n}-{m}-{p}-{a}.json")
        assert row["phase"]==n and row["job"]==[m,p,a] and row["gpu"]==gpu
        assert row["data"]==phase["data"] and row["split"]==phase["split"]
        assert row["model"]==cfg["models"][m] and row["rule"]==phase["arms"][str(a)]
        assert [row["order"],row["seed"]]==phase["pairs"][p]
        names=row["sequence"]
        assert len(names)==tasks==len(row["stages"])
        if fixed:
            assert names==cfg["fixed"]["orders"][row["order"]]
        else:
            assert all(len(z)==10 for z in names) and sorted(sum(names,[]))==list(range(100))
        old=None
        for i,s in enumerate(row["stages"]):
            assert s["stage"]==i+1 and s["frozen"]==(0 if fixed else 10*i)
            assert s["steps"]==(sizes["steps"][names[i]] if fixed else 540)
            assert s["state"]>0 and s["peak"]>0 and s["loop"]>0
            if i:
                assert (s["nparam"]==row["stages"][0]["nparam"] if fixed
                        else s["nparam"]-row["stages"][i-1]["nparam"]==10*([512,192][m]+1))
            if a==99:
                assert s["rates"]==cfg["rates"] and s["loaded"]==old
                old=s["centers"]
                for part,inv in old.items():
                    assert inv["tasks"]==list(range(i+1)) and inv["centers"]>0
            else:
                z=s["checks"]
                assert max(z["errors"]+[z["signature"]])<1e-4 and z["steps"]==s["steps"]
                assert z["stored"]==[20,49][m]+int(fixed) and z["added"]==int(not fixed)
                if i and a in (2,3):
                    assert z["inside"]["count"]==(s["steps"]-32)*z["stored"]
                if i and a==1:
                    assert (z["budget"]["new"]==0)==fixed
                if i and row["rule"] in ("path","joint","joint_length"):
                    assert sum(e["count"] for e in z["paths"])==z["stored"]
                    assert z["inside"]["count"]==(s["steps"]-32)*z["stored"]
                    assert all(0<=v<=z["inside"]["count"]+1e-3 for v in z["activity"])
                    assert all(len(e["path"])==i for e in z["paths"])
                    if row["rule"]!="joint_length":
                        d=z["inside"]
                        assert abs(d["work"]-d["final_work"])<1e-4*d["work"]
                        assert abs(d["applied"]-d["proposal"])<1e-6
                    if row["rule"]!="path":
                        assert (z["budget"]["new"]==0)==fixed
            assert s["total"]==([sizes[row["split"]][k] for k in names[:i+1]] if fixed else [500]*(i+1))
            assert len(s["hits"])==i+1
            for t,(h,total) in enumerate(zip(s["hits"],s["total"])):
                assert type(h)==int and 0<=h<=total
                if not fixed:
                    groups=s["groups"][t]
                    assert len(groups)==i+1 and min(groups)>=0 and sum(groups)==total
                    assert h<=min(s["within"][t],groups[t])<=total and s["within"][t]<=total
        yield row


def safety(r):
    checks=[s["checks"] for s in r["stages"][1:] if "checks" in s]
    if not checks:
        return {}
    result=dict(err=max(max(z["errors"]) for z in checks),coord=max(z["signature"] for z in checks))
    if "budget" in checks[0]:
        result["scale"]=mean(z["budget"]["old_scale"] for z in checks)
        result["fresh"]=mean(z["budget"]["fresh_scale"] for z in checks)
    if "inside" in checks[0]:
        sums={k:sum(z["inside"][k] for z in checks) for k in checks[0]["inside"]}
        result.update(step_pct=100*math.sqrt(sums["correction2"]/sums["norm2"]),
                touched_pct=100*sums["touched"]/sums["count"],
                length_pct=100*math.sqrt(sums["written2"]/sums["norm2"]),
                progress_pct=100*sums["final_work"]/sums["work"],
                risk_pct=100*sums["before"]/sums["norm2"],
                drop_pct=100*(1-sums["applied"]/sums["before"]))
        if "activity" in checks[0]:
            result.update({key:100*sum(z["activity"][i] for z in checks)/sums["count"]
                           for i,key in enumerate(["left_active","right_active","cap","left_in","right_in"])})
    return result


def collect(r,cells,curves):
    m,p,a=r["job"]
    key=dict(model=r["model"],pair=p,order=r["order"],seed=r["seed"],arm=a,
             rule=r["rule"],gpu=r["gpu"],source=r["phase"])
    stages=r["stages"]
    n=len(stages)
    early=n//2
    acc=[]
    within=[]
    for i,s in enumerate(stages):
        cur=[100*h/t for h,t in zip(s["hits"],s["total"])]
        acc.append(cur)
        if "within" in s:
            within.append([100*h/t for h,t in zip(s["within"],s["total"])])
        for j,z in enumerate(cur):
            row=dict(**key,stage=i+1,task=j+1,domain=r["sequence"][j] if n==4 else "",
                     total=s["total"][j],hits=s["hits"][j],acc=z)
            if within:
                row.update(within=within[i][j],gap=within[i][j]-z,group=s["groups"][j][j]/5,
                           newest=s["groups"][j][-1]/5)
            cells.append(row)
        line=dict(**key,stage=i+1,learn=cur[-1],acc=mean(cur),steps=s["steps"],state=s["state"],
                  train=s["loop"]+s["boundary"]+s["setup"])
        if i:
            line.update(old=mean(cur[:-1]),af=mean(max(acc[k][j] for k in range(j,i+1))-cur[j] for j in range(i)))
        if within:
            line.update(within=mean(within[i]),gap=mean(within[i])-mean(cur))
        curves.append(line)
    last=acc[-1]
    values=dict(acc=mean(last),af=curves[-1]["af"],old=mean(last[:-1]),early=mean(last[:early]),first=last[0],
                learn=mean(x[-1] for x in acc),last=last[-1],aaa=mean(map(mean,acc)))
    if within:
        v=within[-1]
        groups=stages[-1]["groups"]
        values.update(within_old=mean(v[:-1]),gap_old=mean(v[:-1])-values["old"],
                      within_early=mean(v[:early]),gap_early=mean(v[:early])-values["early"],
                      within_last=v[-1],gap_last=v[-1]-last[-1],
                      group_old=mean(t[j]/5 for j,t in enumerate(groups[:-1])),
                      newest_old=mean(t[-1]/5 for t in groups[:-1]))
    costs=dict(train_min=sum(z["loop"]+z["setup"]+z["boundary"] for z in stages)/60,
               state_mib=max(z["state"] for z in stages[:-1])/2**20,peak_mib=max(z["peak"] for z in stages)/2**20)
    return dict(**key,**values,**costs,**safety(r))


def decision(d,keys,final):
    two={k:mean(z[k] for z in d) for k in keys}
    wins=sum(z["old"]>0 for z in d)
    ok=two["old"]>0 and two["acc"]>0 and two["af"]<0 and min(two["learn"],two["last"])>=-1
    if final:
        ok=ok and wins>=3 and two["old"]>=.5
    return dict(n=len(d),wins=wins,passed=int(ok),**two)


def analyze(n):
    phase=read(root/f"phase{n}.json")
    fixed=phase["data"]=="domains"
    keys=common+([] if fixed else extra)
    rows=list(load(n))
    sources=phase.get("inherit",{})
    for j,ids in sources.items():
        rows.extend(a for a in load(int(j)) if a["job"][2] in ids)
    cells,curves,runs,summary,pairs,diffs,margins,paths=[],[],[],[],[],[],[],[]
    # Do not compare unpaired restarts or switch devices within a pair.
    lookup={}
    matched={}
    for r in rows:
        m,p,a=r["job"]
        first=r["stages"][0]
        common_state=[r[k] for k in ("data","split","sequence","order","seed","gpu")]+[first["nparam"]]
        assert common_state==matched.setdefault((m,p),common_state)
        if a!=99:
            start=[first.get(k) for k in ("hits","total","within","groups")]
            assert start==matched.setdefault((m,p,-1),start)
        assert (m,p,a) not in lookup
        t=collect(r,cells,curves)
        lookup[m,p,a]=t
        runs.append(t)
        for i,s in enumerate(r["stages"]):
            check=s.get("checks",{})
            if "paths" not in check:
                continue
            for j,side in product(range(i),range(2)):
                squared,path,coh=[sum(z[metric][j][side] for z in check["paths"])
                                  for metric in ("displacement","path","coherent")]
                assert squared>=0 and path>0 and 0<=coh<=check["stored"]
                paths.append(dict(model=r["model"],pair=p,arm=a,stage=i+1,exit=j+1,
                    side=["left","right"][side],squared=squared,path=path,ratio=squared/path,
                    cross=squared-path,positive=100*coh/check["stored"]))
    primary=phase["primary"]
    ids=sorted({r["arm"] for r in runs})
    assert len(runs)==len(ids)*2*len(phase["pairs"])
    assert set(phase["compare"])<=set(ids)
    for m,model in enumerate(cfg["models"]):
        for a in ids:
            by=[v for v in runs if v["model"]==model and v["arm"]==a]
            columns=list(by[0])[list(by[0]).index("acc"):]
            numbers={k:mean(r[k] for r in by) for k in columns}
            sd={k+"_sd":stdev(r[k] for r in by) for k in keys}
            assert all(math.isfinite(z) for z in numbers.values())
            summary.append(dict(model=model,arm=a,rule=by[0]["rule"],n=len(by),**numbers,**sd))
            print(model,a,*[round(numbers[k],3) for k in keys[:8]])
        for a in phase.get("candidates",[primary]):
            for b in phase["compare"]:
                if a==b:
                    continue
                label=dict(model=model,arm=a,ref=b)
                d=[]
                for p,(order_id,seed) in enumerate(phase["pairs"]):
                    x,y=lookup[m,p,a],lookup[m,p,b]
                    diff={k:x[k]-y[k] for k in keys}
                    d.append(dict(**label,pair=p,order=order_id,seed=seed,**diff))
                pairs+=d
                diffs.append(dict(**label,**decision(d,keys,n>=4)))
                if n>=4:
                    for group in ("order","seed"):
                        for v in sorted({q[group] for q in d}):
                            subset=[q for q in d if q[group]==v]
                            assert len(subset)==2
                            margins.append(dict(**label,axis=group,value=v,**{k:mean(z[k] for z in subset) for k in keys}))
    for name,data in [("summary",summary),("streams",runs),("cells",cells),("curves",curves),
                      ("paired",pairs),("contrasts",diffs),("margins",margins),("paths",paths)]:
        write(n,name,data)


if __name__=="__main__":
    import sys
    for arg in sys.argv[1:] or sorted(p.stem.split("-")[1] for p in out.glob("check-*.json")):
        analyze(int(arg))
