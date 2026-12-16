"""Reconstruct every task's spent and selected steps from matched development runs."""
from pathlib import Path
import json
import importlib.util
from statistics import mean

here = Path(__file__).resolve().parent
out = here/"results"
dev = here.parent/"hundred_development_v181"
prior = here.parent/"matrix_signed_response_v185"
spec = importlib.util.spec_from_file_location("locked",prior/"analyze.py")
locked = importlib.util.module_from_spec(spec)
spec.loader.exec_module(locked)
from metrics import read,compare,save,score


def verify(s):
    locked.verify(s,"reset")


def analyze():
    plan = read(here/"plan.json")
    ref = read(dev/"plan.json")
    source = read(prior/"plan.json")
    assert plan["rules"]==["spent","kept"]*2 and plan["baseline"]==[0,0,2,2]
    assert all(plan[k]==source[k] for k in ["heldout","jobs","devices","partition","source",
                  "rate","radius","patches","examples","target","ap_gain","tolerance"])
    records = [read(out/f"run-{k}.json") for k in range(4)]
    times,contrast,decisions,streams = [],[],{},[]
    for offset,(mode,field) in enumerate([("spent","epochs"),("kept","selected_epoch")]):
        pairs = []
        for i in (0,2):
            j=i+offset
            r=read(dev/"results"/f"run-{i}.json")
            full=read(prior/"results"/f"run-{i+1}.json")
            y=records[j]
            assert r["job"]==ref["jobs"][i] and full["job"]==y["job"]==plan["jobs"][j]
            assert full["rule"]==y["optimizer"]=="reset" and full["info"]==y["info"]==r["info"]
            assert full["gpu"]==y["gpu"]==r["gpu"]==4
            seed=y["job"][3]
            caps=[s[field] for s in r["stages"]]
            assert caps==plan["caps"][j]==y["caps"]
            assert y["stages"][0]["masked"]==full["stages"][0]["masked"]
            for task,(u,v,w) in enumerate(zip(r["stages"],y["stages"],full["stages"],strict=True),1):
                allowed = u[field]*67
                assert u["steps"]==67*u["epochs"] and v["selected_step"]<=v["steps"]<=allowed
                times.append(dict(seed=seed,rule=mode,task=task,cap=allowed,
                    reference=u["steps"],reference_selected=u["selected_epoch"]*67,
                    actual=v["steps"],selected=v["selected_step"],
                    original=w["steps"],original_selected=w["selected_step"]))
            base=score(full,source,i+1,[],2,"reset",4,"development",verify)
            candidate=score(y,plan,j,[],2,mode,4,"development",verify)
            contrast.append(dict(seed=seed,rule=mode,**{k:candidate[k]-base[k] for k in
                            ["ap","af","old","learn","last","steps"]}))
            entries=[("FOGO",r),("reset",full),(mode,y)] if not offset else [(mode,y)]
            for role,rec in entries:
                streams.append(dict(seed=seed,role=role,steps=sum(s["steps"] for s in rec["stages"]),
                       selected=sum(s["selected_epoch"]*67 for s in rec["stages"])))
            pairs.append(((i,r,4),(j,y,4)))
        decisions[mode]=compare(here,2,pairs,"development",mode+"-",mode,verify)
    assert len(times)==40 and len(contrast)==4 and len(streams)==8
    save(out,"caps",times)
    save(out,"streams",streams)
    save(out,"vs-normal",contrast)
    summary=dict(budget=decisions["spent"],short_prefix=decisions["kept"],selection=None)
    (out/"decision.json").write_text(json.dumps(summary,indent=2)+"\n")
    for role in ("FOGO","reset","spent","kept"):
        print(role,[mean(r[k] for r in streams if r["role"]==role) for k in ("steps","selected")])


if __name__=="__main__":
    analyze()
