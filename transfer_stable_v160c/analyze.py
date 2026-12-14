"""Paired step, allocation and independent panel diagnostics for v160c."""
from pathlib import Path
from statistics import mean,stdev
import json
import math
import runpy

root=Path(__file__).resolve().parents[1]
engine=runpy.run_path(str(root/"transfer_competition_v160"/"analyze.py"))
cfg=engine["cfg"]
out=engine["out"]
save=engine["save"]
read=engine["read"]
eps=cfg["gate"]["eps"]


def trace():
    rows=[]
    matches=[]
    for j in range(1,len(cfg["pairs"])*3+1):
        p=f"pair-{j:02d}.json"
        item=read(out/p)
        r=read(root/cfg["match"]/"results"/p)
        tag=engine["identity"](j)
        assert tag.items()<=r.items() and item["initial"]==r["initial"]
        for arm in ("base","integer_repair","joint_net","bridge"):
            same=item["arms"][arm]==r["arms"][arm]
            counts=all(item["arms"][arm][s][v]==r["arms"][arm][s][v] for s in ("old","new","check")
                       for v in ("correct","within","stolen","blocked"))
            matches.append(dict(**tag,arm=arm,same=int(same),counts=int(counts)))
            assert counts or arm!="base"
        ac=item["actions"]
        for name,rec in ac["steps"].items():
            angle=0.
            previous=0.
            moves=attempts=0
            for i,step in enumerate(rec["history"],1):
                attempts+=len(step["trials"])
                kept=[v for v in step["trials"] if v["accepted"]]
                assert len(kept)<=1
                assert not kept or kept[0]==step["trials"][-1]
                assert all(t["degrees"]+angle<=cfg["cap_degrees"] for t in step["trials"])
                if kept:
                    k=kept[0]
                    moves+=1
                    angle+=k["degrees"]
                    if "pressure" in cfg["goals"][name]:
                        assert k["change"]["pressure"]<=previous
                    previous=k["change"]["pressure"]
                    assert k["correct"]>=ac["start"]["correct"]-cfg["allow_miss"]
                    assert k["ce"]<=ac["start"]["ce"]+cfg["delta_ce"]
                else:
                    assert i==len(rec["history"])
                proof=step["proof"]
                assert min(proof["lower"],proof["gap"])>=-1.e-8
                rows.append(dict(**tag,arm=name,iteration=i,attempts=len(step["trials"]),accepted=int(bool(kept)),
                    degrees=angle,initial_relative=kept[0]["relative"] if kept else None,
                    proxy=previous,lower=proof["lower"],gap=proof["gap"],
                    max_orth=max([z["orth"] for z in step["trials"]]+[0.]),
                    max_norm_error=max([z["norm_error"] for z in step["trials"]]+[0.]),
                    **step["block"]))
                rows[-1].setdefault("pilot",None)
            assert angle==rec["degrees"] and moves<=cfg["max_updates"]
            assert len(rec["history"])<=(1 if name in ("bridge","one") else cfg["max_updates"])
    save("steps",rows)
    save("replication",matches)
    return rows


def contrast(rows,steps):
    db={(r["order"],r["kind"],r["arm"]):r for r in rows}
    main=cfg["gate"]["primary"]
    models=cfg["settings"]
    orders=engine["orders"]
    draws=engine["draws"]
    table=[]
    parts=[]
    for group,kinds in dict(vision=models[:2],all=models,**{x:[x] for x in models}).items():
        for name in cfg["goals"]:
            z=[x for x in steps if x["kind"] in kinds and x["arm"]==name]
            first=[x for x in z if x["iteration"]==1]
            ids=[x["i"] for x in first]
            assert len(set(ids))==len(kinds)*len(orders)
            used=[sum(q["accepted"] for q in z if q["i"]==i) for i in ids]
            parts.append(dict(group=group,arm=name,n=len(first),rms=mean(r["rms"] for r in first),
                zero=mean(r["zero"] for r in first),moves=mean(used),fallback=used.count(0),
                multi=sum(v>1 for v in used),angle=mean(max(q["degrees"] for q in z if q["i"]==i) for i in ids)))
        for arm,ref in [(main,k) for k in cfg["goals"] if k!=main]+[("one","bridge"),("plain","bridge")]:
            for metric in ("old","new","avg","forget","old_blocked","old_within","new_blocked","check",
                           "old_pressure","new_pressure"):
                vals=[mean(db[o,k,arm][metric]-db[o,k,ref][metric] for k in kinds) for o in orders]
                hi=sum(v>eps for v in vals)
                lo=sum(v< -eps for v in vals)
                d=dict(group=group,arm=arm,reference=ref,metric=metric,delta=mean(vals),sd=stdev(vals),
                       above=hi,tied=len(orders)-hi-lo,below=lo,lo=None,hi=None)
                if metric in ("old","new","avg","old_blocked") and (group=="vision" or ref=="bridge"):
                    boot=sorted(sum(vals[j] for j in b)/len(b) for b in draws)
                    d["lo"],d["hi"]=boot[math.ceil(.025*len(boot))-1],boot[math.ceil(.975*len(boot))-1]
                table.append(d)
    save("increment",table)
    save("allocation",parts)


if __name__=="__main__":
    rows=engine["collect"]()
    engine["decision"](engine["summarize"](rows))
    contrast(rows,trace())
