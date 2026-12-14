"""Reconstruct every acceptance and conditional solve from aggregate records."""
from pathlib import Path
from statistics import mean
import math
import runpy

root=Path.cwd().parent
metrics=runpy.run_path(str(root/"transfer_reserve_v161"/"analyze.py"))
engine=metrics["engine"]
cfg=engine["cfg"]
out=engine["out"]
read,save=engine["read"],engine["save"]
eps=cfg["gate"]["eps"]
new_keys=("within","outside","probe_in","probe_out")
old_keys=("pressure","teacher")


def check_sweeps():
    rows=[]
    calls=[]
    tests=[]
    matches=[]
    for i in range(1,3*len(cfg["pairs"])+1):
        tag=engine["identity"](i)
        file=f"pair-{i:02d}.json"
        record=read(out/file)
        a=record["actions"]
        if cfg.get("match"):
            ref=read(root/cfg["match"]/"results"/file)
            assert tag.items()<=ref.items() and record["initial"]==ref["initial"]
            for arm in cfg["replicate"]:
                p=record["arms"][arm]
                q=ref["arms"][arm]
                counts=all(p[s][key]==q[s][key] for s in ("old","new","check")
                           for key in ("correct","within","blocked","stolen"))
                assert counts or arm!="base"
                matches.append(dict(**tag,arm=arm,same=int(p==q),counts=int(counts)))
        base=a["steps"]["plain"]
        heads=[z for h in base["history"] for z in h["trials"] if z["accepted"]]
        angles=[v["degrees"] for v in heads]
        n=len(heads)
        assert sum(angles)==base["degrees"] and n<=cfg["max_updates"]
        ceiling=dict(pressure=heads[-1]["change"]["pressure"] if n else 0.,teacher=a["final"]["teacher"])
        assert a["fit"]["base"]==a["adam_fit"]
        for arm,plan in cfg["plans"].items():
            trial=a["steps"][arm]
            tag2=dict(**tag,arm=arm)
            fit=a["fit"][arm]
            assert fit["n"]==a["start"]["n"]
            delta=100*(fit["correct"]-a["fit"]["joint_net"]["correct"])/fit["n"]
            moves=n
            if plan=="reference":
                moves=sum(t["accepted"] for s in trial["history"] for t in s["trials"])
            else:
                assert trial["degrees"]==base["degrees"]
            meta=dict(moves=moves,adjusted=0,positions=0,free=0,spent=0,tilt=0.,share=0.,
                      edit=0.,teacher=0.,pressure=0.,fit=delta)
            if plan=="fit":
                arc=a["arcs"][arm]
                assert arc["moves"]==n
                chosen=[v for v in arc["attempts"] if v["accepted"]]
                assert len(chosen)==int(arc["tilt"]>0)
                meta.update(adjusted=len(chosen),positions=n*len(chosen),tilt=arc["tilt"],edit=arc["edit"])
                if chosen:
                    path=chosen[0]["path"]
                    assert [x["degrees"] for x in path]==angles
                    assert all(x["accepted"] for x in path)
                    end=path[-1]
                    meta.update(teacher=end["teacher"]-ceiling["teacher"],
                                pressure=end["change"]["pressure"]-ceiling["pressure"])
            elif plan!="reference":
                block=a["sweeps"][arm]
                log=block["history"]
                order=list(range(n,0,-1))
                if plan in ("last","last_free"):
                    order=order[:1]
                assert order==[p["position"] for p in log]
                if n:
                    r="last_free" if plan in ("last_free","fixed","budget") else "last"
                    assert log[0]==a["sweeps"][r]["history"][0]
                held={k:0. for k in old_keys}
                chosen=None
                for step in log:
                    pos=step["position"]
                    assert step["slack"]==held and min(held.values())>=0
                    seq=step["proposals"]
                    extras=step["alternatives"]
                    joint=step["proof"]
                    cert=step["solution"]
                    assert [v["tilt"] for v in seq]==cfg["tilts"][:len(seq)]
                    assert [v["share"] for v in extras]==cfg["blend"][:len(extras)]
                    assert all(x["share"]==0. for x in seq)
                    assert all(x["tilt"]==step["tilt"] for x in extras)
                    assert (not seq)==(joint["lower"]<=0)
                    assert not extras or plan in ("last_free","fixed","budget")
                    assert bool(extras)==(cert["status"]=="solved")
                    if cert["status"]=="solved":
                        assert abs(cert["gap"])<=cfg["gap_tolerance"] and cert["slack"]>=-cfg["slack_tolerance"]
                        assert abs(cert["lower"]-min(cert["gains"][s] for s in new_keys))<eps
                        for s in old_keys:
                            floor=-held[s]/(math.radians(step["tilt"])*cert["scale"][s]) if plan=="budget" else 0.
                            assert abs(max(-1.,floor)-cert["floors"][s])<eps
                            assert cert["gains"][s]>=cert["floors"][s]-cfg["slack_tolerance"]
                    joint_new=min(joint["derivative"][key] for key in new_keys)
                    for typ,attempts in (("joint",seq),("release",extras)):
                        for j,h in enumerate(attempts,1):
                            path=h["path"]
                            assert h["block_error"]<1.e-9 and path and pos+len(path)-1<=n
                            prev=heads[pos-2]["change"]["pressure"] if pos>1 else 0.
                            for z,v in enumerate(path,pos):
                                assert v["position"]==z and v["degrees"]==angles[z-1]
                                assert v["orth"]<2.e-10 and v["norm_error"]<1.e-5
                                count=v["correct"]>=a["start"]["correct"]-cfg["allow_miss"]
                                ce=v["ce"]<=a["start"]["ce"]+cfg["delta_ce"]
                                risk=v["change"]["pressure"]<=prev
                                assert (count and ce and risk)==v["accepted"]
                                assert v["accepted"] or z==pos+len(path)-1
                                prev=v["change"]["pressure"]
                            valid=v["accepted"] and z==n
                            press=valid and prev<=ceiling["pressure"]
                            teacher=valid and v["teacher"]<=ceiling["teacher"]
                            assert valid==h["prefix"] and h["accepted"]==(press and teacher)
                            assert not h["accepted"] or j==len(attempts)
                            tests.append(dict(**tag2,position=pos,mode=typ,attempt=j,tilt=h["tilt"],share=h["share"],
                                stopped=z,prefix=int(valid),count=int(count),ce=int(ce),risk=int(risk),
                                pressure=int(press),teacher=int(teacher),accepted=int(h["accepted"]),
                                block_error=h["block_error"],orth=max(x["orth"] for x in path),
                                norm_error=max(x["norm_error"] for x in path)))
                    joint_ok=bool(seq and seq[-1]["accepted"])
                    uses=bool(extras and extras[-1]["accepted"])
                    assert not uses or joint_ok
                    assert (step["tilt"]>0)==joint_ok and (step["share"]>0)==uses
                    assert joint_ok or not seq or len(seq)==len(cfg["tilts"])
                    assert uses or not extras or len(extras)==len(cfg["blend"])
                    spend=False
                    if joint_ok:
                        trial_pick=(extras if uses else seq)[-1]
                        assert (step["tilt"],step["share"])==(trial_pick["tilt"],trial_pick["share"])
                        chosen=trial_pick["path"][-1]
                        predicted=joint_new
                        if uses:
                            q=step["share"]
                            def gain(k):
                                return joint["derivative"][k]*(1-q)+cert["gains"][k]*q
                            predicted=min(gain(k) for k in new_keys)
                            assert min(gain(k)-cert["floors"][k] for k in old_keys)>=-cfg["slack_tolerance"]
                            assert predicted>=joint_new-cfg["gap_tolerance"]
                        assert abs(predicted-step["predicted"])<eps
                        actual=dict(pressure=chosen["change"]["pressure"],teacher=chosen["teacher"])
                        updated={k:ceiling[k]-actual[k] for k in old_keys}
                        spend=any(updated[k]<held[k] for k in old_keys)
                        held=updated
                        meta["positions"]+=1
                        meta["free"]+=int(uses)
                        meta["spent"]+=int(spend)
                        meta["tilt"]+=step["tilt"]
                        meta["share"]+=step["share"]
                    calls.append(dict(**tag2,position=pos,attempts=len(seq),released_trials=len(extras),
                        tilt=step["tilt"],share=step["share"],status=cert["status"],solver_ok=cert.get("solver_success"),
                        joint_new=joint_new,predicted=step["predicted"],gap=cert.get("gap"),slack=cert.get("slack"),
                        pressure_margin=step["slack"]["pressure"],teacher_margin=step["slack"]["teacher"],
                        pressure_floor=cert.get("floors",{}).get("pressure"),
                        teacher_floor=cert.get("floors",{}).get("teacher"),spent=int(spend)))
                for s in old_keys:
                    assert -held[s]==block[s]
                if chosen:
                    final=trial["trials"][0]
                    assert all(final[k]==chosen[k] for k in ("teacher","change","ce","correct","relative"))
                meta.update(teacher=block["teacher"],pressure=block["pressure"],
                            edit=block["edit"],adjusted=int(block["edit"]>0))
            assert max(meta["teacher"],meta["pressure"])<=0.
            if plan!="reference" and meta["edit"]==0.:
                assert record["arms"][arm]==record["arms"]["plain"] and fit==a["fit"]["plain"]
            rows.append(dict(**tag2,**meta))
    if matches:
        save("replication",matches)
    save("edits",rows)
    save("tests",tests)
    save("steps",calls)
    return rows,calls,tests


def behavior(rows,calls,tests):
    actions=metrics["table"]("actions")
    report=[]
    for group,kinds in metrics["groups"].items():
        for arm,mode in cfg["plans"].items():
            def take(entries):
                return [a for a in entries if a["kind"] in kinds and a["arm"]==arm]
            u,q,w,t=map(take,(actions,rows,calls,tests))
            assert len(q)==len(u)==len(kinds)*len(cfg["pairs"])
            r=dict(group=group,arm=arm,n=len(q),rest=sum(v["moves"]==0 for v in q),
                   edits=sum(v["adjusted"] for v in q),moves=mean(v["moves"] for v in q),
                   slots=len(w),changed=sum(v["positions"] for v in q),projections=sum(v["free"] for v in q),
                   uses=sum(v["spent"] for v in q),releases=sum(v["free"]>0 for v in q),
                   projected=sum(v["status"]=="solved" for v in w),trials=len(t),
                   failures=sum(not v["prefix"] for v in t),
                   veto=sum(v["prefix"] and not v["accepted"] for v in t),
                   tilt=mean(v["tilt"] for v in q),edit=mean(v["edit"] for v in q),
                   fit_delta=mean(v["fit"] for v in q),teacher=mean(v["teacher"] for v in q),
                   pressure=mean(v["pressure"] for v in q))
            for k in ("degrees","relative","a_delta","check","old","new","avg","old_blocked","new_blocked"):
                r[k]=mean(float(v[k]) for v in u)
            report.append(r)
    save("behavior",report)


if __name__=="__main__":
    entries=check_sweeps()
    db=engine["summarize"](engine["collect"]())
    engine["decision"](db)
    metrics["paired"](db)
    behavior(*entries)
    runpy.run_path("tradeoff.py",run_name="__main__")
