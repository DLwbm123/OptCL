"""Summary of locked paired outcomes. Uses aggregate records only."""
from pathlib import Path
from statistics import mean,stdev
import csv
import json
import math
import random

here=Path.cwd()
out=here/"results"


def read(p):
    return json.loads(p.read_text())


cfg=read(here/"lock.json")
eps=cfg["gate"]["eps"]
main=cfg["gate"]["primary"]
J="joint_net"
H="integer_repair"
models=cfg["settings"]
orders=[o for o,s in cfg["pairs"]]
arms=[J,"base",H,*cfg["goals"]]
rng=random.Random(cfg["seed_offset"])
draws=[rng.choices(range(len(orders)),k=len(orders)) for _ in range(cfg["draws"])]
measures=("initial","old","new","avg","forget","old_within","old_blocked","new_within","new_blocked")
detail=("check","check_blocked","old_pressure","new_pressure","check_pressure",
        "old_stolen","new_stolen","old_won","old_lost","new_won","new_lost")


def save(name,rows):
    with (out/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def identity(i):
    return dict(i=i,kind=models[(i-1)%3],order=cfg["pairs"][(i-1)//3][0],
                seed=cfg["pairs"][(i-1)//3][1])


def outcome(item,tag,arm,p):
    row=dict(**tag,arm=arm,initial=item["initial"]["seen"])
    for section in ("old","new","check"):
        q=p[section]
        n=q["n"]
        assert n==((120 if section=="check" else 300) if tag["kind"]=="language"
                   else (150 if section=="check" else 500))
        assert 0<=q["correct"]<=q["restricted"]<=q["within"]<=n
        assert q["within"]-q["correct"]==q["blocked"]
        assert 0<=q["stolen"]<=q["blocked"]
        if tag["kind"]!="language":
            assert q["stolen"]==q["blocked"] and q["outside"]==0
        for key in ("correct","within","blocked","stolen","outside","restricted","correct_won","correct_lost"):
            name=section if key=="correct" else section+"_"+key.replace("correct_","")
            row[name]=100*q[key]/n
        row[section+"_pressure"]=q["pressure"]
    row.update(avg=(row["old"]+row["new"])*.5,forget=row["initial"]-row["old"])
    assert all(math.isfinite(row[k]) for k in (*measures,*detail))
    return row


def collect():
    assert cfg["frozen"] and cfg["split"]=="development" and len(orders)==len(set(orders))
    assert sum(cfg["cohorts"].values(),[])==orders
    count=3*len(orders)
    assert len(list(out.glob("pair-??.json")))==count and sorted(sum(cfg["lanes"],[]))==list(range(1,count+1))
    rows=[]
    actions=[]
    resources=[]
    matching=[]
    for i in range(1,count+1):
        tag=identity(i)
        item=read(out/f"pair-{i:02d}.json")
        assert tag.items()<=item.items() and item["split"]=="development"
        assert item["steps"]==cfg["steps"]["language" if item["kind"]=="language" else "vision"]
        assert set(item["arms"])==set(arms) and set(item["actions"]["steps"])==set(cfg["goals"])
        points={name:outcome(item,tag,name,item["arms"][name]) for name in arms}
        rows.extend(points.values())
        for r in points.values():
            for s in ("old","new","check"):
                assert abs(r[s]-points[J][s]-r[s+"_won"]+r[s+"_lost"])<eps
        if cfg.get("match_saved",True):
            before=read(here.parent/cfg["reuse"]/"results"/f"pair-{i:02d}.json")
            assert tag.items()<=before.items() and item["initial"]==before["initial"]
            for arm in ("base",H,J):
                gaps={}
                for s in ("old","new","check"):
                    for key in ("correct","within","restricted","outside"):
                        gaps[s+"_"+key]=item["arms"][arm][s][key]-before["arms"][arm][s][key]
                same=all(x==0 for x in gaps.values())
                assert same or arm!="base",(tag,gaps)
                matching.append(dict(**tag,arm=arm,same=int(same),**gaps))
        ac=item["actions"]
        for arm,trial in ac["steps"].items():
            p=trial["proof"]
            selected=[v for v in trial["trials"] if v["accepted"]]
            assert len(selected)==int(trial["degrees"]>0)
            if selected:
                x=selected[0]
                assert x["degrees"]==trial["degrees"] and x["orth"]<2.e-10 and x["norm_error"]<1.e-5
                assert x["ce"]<=ac["start"]["ce"]+cfg["delta_ce"]
                assert x["correct"]>=ac["start"]["correct"]-cfg["allow_miss"]
                for term in set(cfg["goals"][arm])&set(ac["proxy"]):
                    assert x["change"][term]<=0
            else:
                assert all(points[arm][q]==points[J][q] for q in measures)
            row=dict(**tag,arm=arm,degrees=trial["degrees"],attempts=len(trial["trials"]),
                moved=int(bool(selected)),certified=p["lower"],upper=p["upper"],gap=p["gap"],
                solver_ok=int(p["solver_success"]),relative=selected[0]["relative"] if selected else 0.,
                norm_error=max([v["norm_error"] for v in trial["trials"]]+[0.]),
                orth_error=max([v["orth"] for v in trial["trials"]]+[0.]),
                old_proxy=selected[0]["change"]["pressure"] if selected else 0.,
                a_delta=100*(selected[0]["correct"]-ac["start"]["correct"])/ac["start"]["n"] if selected else 0.,
                a_ce=selected[0]["ce"]-ac["start"]["ce"] if selected else 0.)
            for k in ("old","new","avg","check","old_blocked","new_blocked","old_pressure","new_pressure"):
                row[k]=points[arm][k]-points[J][k]
            actions.append(row)
        stats=item["sketch"]
        resources.append(dict(**tag,**{k:item[k] for k in ("seconds","peak_mib","collect_seconds","sketch_seconds",
                  "parent_seconds","choose_seconds","audit_seconds","old_bytes")},sketch_bytes=stats["bytes"],
                  energy=stats["energy"],shift_ratio=ac["shift_ratio"]))
    if matching:
        save("replay_check",matching)
    save("resources",resources)
    save("streams",rows)
    save("actions",actions)
    return rows


def references():
    records=[]
    targets=cfg.get("external",["muon","fogo"])
    for i in range(1,3*len(orders)+1):
        tag=identity(i)
        for arm in targets:
            if arm=="fogo" and tag["kind"]=="language":
                continue
            index=2*(i-1)+1+(arm=="fogo")
            item=read(here.parent/cfg["reference"]/"results"/f"pair-{index:02d}.json")
            assert tag.items()<=item.items() and item["arm"]==arm and item["split"]=="development"
            row=dict(**tag,arm=arm,initial=item["initial"]["seen"])
            assert row["initial"]>0
            for k in ("old","new"):
                s=item["panels"][k]
                assert s["n"]==(300 if tag["kind"]=="language" else 500)
                row[k]=100*s["correct"]/s["n"]
                row[k+"_within"]=100*s["within"]/s["n"]
                row[k+"_blocked"]=row[k+"_within"]-row[k]
            row.update(avg=(row["old"]+row["new"])/2,forget=row["initial"]-row["old"])
            records.append(row)
    if records:
        save("external",records)
    return records,targets


def summarize(rows):
    ext,targets=references()
    db={(r["order"],r["kind"],r["arm"]):r for r in rows+ext}
    assert len(db)==len(rows)+len(ext)
    stats=[]
    diffs=[]
    contrasts=[]
    for group,kinds in dict(all=models,vision=models[:2],**{k:[k] for k in models}).items():
        applicable=[x for x in arms+targets if all((o,k,x) in db for o in orders for k in kinds)]
        s={}
        for arm in applicable:
            keys=measures+detail if arm in arms else measures
            for o in orders:
                s[arm,o]={k:mean(db[o,t,arm][k] for t in kinds) for k in keys}
            line=dict(group=group,arm=arm,orders=len(orders),n=len(orders)*len(kinds))
            for key in (*measures,*detail):
                y=[s[arm,o][key] for o in orders] if key in keys else []
                line[key]=mean(y) if y else None
                line[key+"_sd"]=stdev(y) if y else None
            stats.append(line)
        for arm in [main,J]+[x for x in cfg["goals"] if x!=main]:
            for ref in applicable:
                if arm==ref or (arm!=main and ref not in ("base",J,"fogo")):
                    continue
                lines=[]
                for o in orders:
                    one=dict(group=group,arm=arm,reference=ref,order=o,seed=db[o,kinds[0],arm]["seed"])
                    for key in (*measures,*detail):
                        one[key]=s[arm,o][key]-s[ref,o][key] if key in s[ref,o] else None
                    assert abs(one["initial"]-one["old"]-one["forget"])<eps
                    assert abs(one["old_within"]-one["old_blocked"]-one["old"])<eps
                    assert abs(one["avg"]*2-one["new"]-one["old"])<eps
                    lines.append(one)
                diffs.extend(lines)
                for k in (*measures,*detail):
                    v=[r[k] for r in lines if r[k] is not None]
                    if not v:
                        continue
                    higher=sum(x>eps for x in v)
                    lower=sum(x< -eps for x in v)
                    y=dict(group=group,arm=arm,reference=ref,metric=k,delta=mean(v),sd=stdev(v),
                        above=higher,tied=len(v)-higher-lower,below=lower,lo=None,hi=None)
                    if arm==main and ref in ("base",J,"fogo","teacher","muon","target","memory","no_transport") and k in ("old","new","avg","forget","old_blocked","old_within"):
                        boot=sorted(sum(v[j] for j in idx)/len(v) for idx in draws)
                        y.update(lo=boot[math.ceil(.025*len(boot))-1],hi=boot[math.ceil(.975*len(boot))-1])
                    contrasts.append(y)
    save("summary",stats)
    save("by_order",diffs)
    save("contrasts",contrasts)
    return db


def decision(db):
    report={}
    for cohort,batch in cfg["cohorts"].items():
        assert len(batch)==3
        def delta(kind,order,key,r="base",arm=main):
            return db[order,kind,arm][key]-db[order,kind,r][key]
        per_model={k:mean(delta(k,o,"avg") for o in batch) for k in models}
        per_order={o:mean(delta(k,o,"avg") for k in models) for o in batch}
        avg=mean(per_model.values())
        assert abs(avg-mean(per_order.values()))<eps
        by_model=sum(x>eps for x in per_model.values())
        by_order=sum(x>eps for x in per_order.values())
        def pool(kinds,key,ref,arm=main):
            return mean(delta(k,o,key,ref,arm) for k in kinds for o in batch)
        vs_base={key:pool(models,key,"base") for key in ("old","new","avg")}
        vs_j={key:pool(models[:2],key,J) for key in ("old","new","avg","old_blocked","old_within")}
        tail=min(delta(k,o,"avg") for k in models for o in batch)
        entry=dict(exploration_pass=(avg>eps and by_model>=cfg["gate"]["positive_models"]
                       and by_order>=cfg["gate"]["positive_orders"]),by_model=per_model,by_order=per_order,
                       worst=tail,vs_base=vs_base,vision_vs_parent=vs_j)
        if (batch[0],"cnn","fogo") in db:
            entry["vision_vs_fogo"]={k:pool(models[:2],k,"fogo") for k in ("old","new","avg","forget")}
            entry["parent_forget_gap"]=pool(models[:2],"forget","fogo",J)
            assert abs(entry["parent_forget_gap"]-entry["vision_vs_fogo"]["forget"]-vs_j["old"])<eps
        report[cohort]=entry
        print(cohort,"gate",entry["exploration_pass"],"gain",round(avg,4),"vision vs J",
              {k:round(v,4) for k,v in vs_j.items()})
    (out/"decision.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    decision(summarize(collect()))
