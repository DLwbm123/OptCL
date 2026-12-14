"""Exact path, veto and endpoint audit for the fixed-budget comparison."""
from pathlib import Path
from statistics import mean
import runpy

root=Path.cwd().parent
tools=runpy.run_path(str(root/"transfer_reserve_v161"/"analyze.py"))
engine=tools["engine"]
cfg=tools["cfg"]
out=tools["out"]
read,save,table=tools["read"],tools["save"],tools["table"]


def fidelity():
    steps=[]
    edits=[]
    tries=[]
    matches=[]
    for i in range(1,3*len(cfg["pairs"])+1):
        tag=engine["identity"](i)
        file=f"pair-{i:02d}.json"
        item=read(out/file)
        if cfg.get("match"):
            r=read(root/cfg["match"]/"results"/file)
            assert tag.items()<=r.items() and r["initial"]==item["initial"]
            for arm in cfg.get("replicate",["base","integer_repair","joint_net","two","plain"]):
                same=r["arms"][arm]==item["arms"][arm]
                counts=all(r["arms"][arm][s][k]==item["arms"][arm][s][k]
                           for s in ("old","new","check") for k in ("correct","within","blocked","stolen"))
                assert counts or arm!="base"
                matches.append(dict(**tag,arm=arm,same=int(same),counts=int(counts)))
        a=item["actions"]
        assert a["fit"]["base"]==a["adam_fit"]
        start=a["start"]
        path=a["steps"]["plain"]
        seq=[v["degrees"] for h in path["history"] for v in h["trials"] if v["accepted"]]
        assert sum(seq)==path["degrees"] and len(seq)<=cfg["max_updates"]
        limit=path["trials"][0]["change"]["pressure"] if seq else 0.
        for arm,obj in a["steps"].items():
            fm=a["fit"][arm]
            assert fm["n"]==start["n"]
            fit=100*(fm["correct"]-a["fit"]["joint_net"]["correct"])/fm["n"]
            if cfg["plans"][arm]=="reference":
                num=sum(v["accepted"] for h in obj["history"] for v in h["trials"])
                edits.append(dict(**tag,arm=arm,moves=num,reason="reference",attempts=0,tilt=0.,edit=0.,
                                  fit=fit,change_teacher=0.,change_proxy=0.))
                continue
            row=a["arcs"][arm]
            assert row["moves"]==len(seq) and obj["degrees"]==path["degrees"]
            tilts=[x["tilt"] for x in row["attempts"]]
            assert tilts==cfg["tilts"][:len(tilts)]
            changed=[v for v in row["attempts"] if v["accepted"]]
            if row["tilt"]:
                assert len(changed)==1 and changed[0]==row["attempts"][-1]
                assert changed[0]["tilt"]==row["tilt"] and row["edit"]>0
                assert obj["trials"][0]["ce"]==changed[0]["path"][-1]["ce"]
            else:
                assert not changed and row["edit"]==0
                assert item["arms"][arm]==item["arms"]["plain"] and fm==a["fit"]["plain"]
            for j,trial in enumerate(row["attempts"],1):
                seq2=trial["path"]
                assert [v["degrees"] for v in seq2]==seq[:len(seq2)]
                last=0.
                for index,v in enumerate(seq2,1):
                    assert v["block_error"]<1.e-9 and v["orth"]<2.e-10 and v["norm_error"]<1.e-5
                    enough=v["correct"]>=start["correct"]-cfg["allow_miss"]
                    ce=v["ce"]<=start["ce"]+cfg["delta_ce"]
                    risk=v["change"]["pressure"]<=last
                    assert v["accepted"]==(enough and ce and risk)
                    assert v["accepted"] or index==len(seq2)
                    last=v["change"]["pressure"]
                    steps.append(dict(**tag,arm=arm,attempt=j,step=index,tilt=trial["tilt"],angle=v["degrees"],
                        count=int(enough),ce=int(ce),risk=int(risk),ok=int(v["accepted"]),relative=v["relative"],
                        norm_error=v["norm_error"],orth=v["orth"],block_error=v["block_error"]))
                prefix=len(seq2)==len(seq) and all(v["accepted"] for v in seq2)
                old=prefix and last<=limit
                teacher=prefix and seq2[-1]["teacher"]<=a["final"]["teacher"]
                ok=prefix and ((old and teacher) or arm=="no_final")
                assert (prefix,old,teacher,ok)==tuple(trial[k] for k in ("prefix","old_ok","teacher_ok","accepted"))
                tries.append(dict(**tag,arm=arm,tilt=trial["tilt"],prefix=int(prefix),pressure=int(old),
                    teacher=int(teacher),accepted=int(ok),stopped=len(seq2)))
            final=changed[0]["path"][-1] if changed else None
            edits.append(dict(**tag,arm=arm,moves=len(seq),reason=row["reason"],attempts=len(tilts),
                tilt=row["tilt"],edit=row["edit"],fit=fit,
                change_teacher=final["teacher"]-a["final"]["teacher"] if final else 0.,
                change_proxy=final["change"]["pressure"]-limit if final else 0.))
    if matches:
        save("replication",matches)
    save("steps",steps)
    save("tests",tries)
    save("edits",edits)
    return edits,tries


def behavior(edits,trials):
    actions=table("actions")
    rows=[]
    for group,kinds in tools["groups"].items():
        for arm in cfg["plans"]:
            def take(xs):
                return [r for r in xs if r["kind"] in kinds and r["arm"]==arm]
            a,q,w=take(actions),take(edits),take(trials)
            assert len(a)==len(q)==len(cfg["pairs"])*len(kinds)
            counts=[r["moves"] for r in q]
            row=dict(group=group,arm=arm,n=len(q),rest=counts.count(0),moves=mean(counts),
                multi=sum(v>1 for v in counts),third=counts.count(3),
                edits=sum(r["tilt"]>0 for r in q),refused=sum(r["reason"]=="rejected" for r in q),
                flat=sum(r["reason"]=="flat" for r in q),tilt=mean(r["tilt"] for r in q),
                edit=mean(r["edit"] for r in q),tries=len(w),prefix=sum(t["prefix"] for t in w),
                veto=sum(t["prefix"] and not (t["pressure"] and t["teacher"]) for t in w),
                fit_delta=mean(r["fit"] for r in q),teacher=mean(r["change_teacher"] for r in q),
                pressure=mean(r["change_proxy"] for r in q))
            for key in ("degrees","relative","a_delta","check","old","new","avg","old_blocked","new_blocked"):
                row[key]=mean(float(r[key]) for r in a)
            rows.append(row)
    save("behavior",rows)


def main():
    edits,tries=fidelity()
    db=engine["summarize"](engine["collect"]())
    engine["decision"](db)
    tools["paired"](db)
    behavior(edits,tries)


if __name__=="__main__":
    main()
