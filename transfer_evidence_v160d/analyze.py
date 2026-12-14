"""Conditional and group-mass diagnostics, with the original paired gate."""
from pathlib import Path
from statistics import mean
import math
import runpy

root=Path(__file__).resolve().parents[1]
engine=runpy.run_path(str(root/"transfer_competition_v160"/"analyze.py"))
cfg=engine["cfg"]
save=engine["save"]
read=engine["read"]
out=engine["out"]


def audit():
    matches=[]
    diagnostics=[]
    for i in range(1,len(cfg["pairs"])*3+1):
        name=f"pair-{i:02d}.json"
        item=read(out/name)
        before=read(root/cfg["match"]/"results"/name)
        assert item["initial"]==before["initial"]
        tag=engine["identity"](i)
        assert tag.items()<=before.items()
        for arm in ("base","integer_repair","joint_net","bridge"):
            same=item["arms"][arm]==before["arms"][arm]
            counts=all(item["arms"][arm][s][k]==before["arms"][arm][s][k] for s in ("old","new","check")
                        for k in ("correct","within","blocked","stolen"))
            matches.append(dict(**tag,arm=arm,same=int(same),counts=int(counts)))
            assert arm!="base" or counts
        ac=item["actions"]
        for key,panel in ac["panels"].items():
            assert panel["split_error"]<1.e-4
            assert abs(panel["full"]-panel["conditional"]-panel["mass"])<1.e-4
            diagnostics.append(dict(**tag,panel=key,accuracy=100*panel["correct"]/panel["n"],**panel))
    save("replication",matches)
    save("signals",diagnostics)


def paired(rows):
    db={(r["order"],r["kind"],r["arm"]):r for r in rows}
    orders=engine["orders"]
    samples=engine["draws"]
    eps=cfg["gate"]["eps"]
    results=[]
    models=cfg["settings"]
    main=cfg["gate"]["primary"]
    for group,kinds in dict(all=models,vision=models[:2],**{x:[x] for x in models}).items():
        comparisons=[(k,"bridge") for k in cfg["sources"] if k!="bridge"]
        comparisons.extend([(main,r) for r in ("conditional","mass","opposite","teacher_fit","new_fit","all_fit")])
        for arm,ref in comparisons:
            for key in ("old","new","avg","old_blocked","old_within","new_blocked","check","old_pressure","new_pressure"):
                v=[mean(db[o,m,arm][key]-db[o,m,ref][key] for m in kinds) for o in orders]
                pos=sum(x>eps for x in v)
                neg=sum(x< -eps for x in v)
                row=dict(group=group,arm=arm,reference=ref,metric=key,delta=mean(v),above=pos,tied=len(v)-pos-neg,
                         below=neg,lo=None,hi=None)
                if (group=="vision" or (arm==main and ref=="bridge")) and key in ("old","new","avg","old_blocked"):
                    draws=sorted(sum(v[j] for j in ids)/len(ids) for ids in samples)
                    row["lo"],row["hi"]=draws[math.ceil(.025*len(draws))-1],draws[math.ceil(.975*len(draws))-1]
                results.append(row)
    save("increment",results)


if __name__=="__main__":
    records=engine["collect"]()
    engine["decision"](engine["summarize"](records))
    audit()
    paired(records)
