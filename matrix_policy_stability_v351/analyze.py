"""Reconstruct rollout-level diagnostics, including the first gradient threshold crossing."""
from pathlib import Path
from statistics import mean
import math
import importlib.util

here=Path(__file__).resolve().parent
out=here/"results"
spec=importlib.util.spec_from_file_location("aggregate",here.parent/'matrix_policy_transfer_v349'/'analyze.py')
tools=importlib.util.module_from_spec(spec)
spec.loader.exec_module(tools)
cfg=tools.read(here/"plan.json")
U=cfg["epochs"]*cfg["buffer"]//cfg["batch"]


def group(record,z,tag):
    sizes=record["elements"]
    w=tools.window(z)
    n=U*len(z)
    over=sum(x["over_limit"] for x in z)
    first=next((x["first"] for x in z if x["first"] is not None),None)
    assert bool(first)==(over>0)
    row=dict(name=record["name"],window=tag,steps=cfg["buffer"]*len(z),
             episodes=w["episodes"] if w else 0,ret=w["reward"] if w else None,
             action_cost=w["cost"] if w else None,duration=w["length"] if w else None,
             kl=mean(x["logs"][2] for x in z),clipped=mean(x["logs"][3] for x in z),
             max_gradient=max(x["max_grad"] for x in z),over=over,first=first)
    for j,(k,num) in enumerate(sizes.items()):
        row[k]=math.sqrt(sum(x["displaced"][j] for x in z)/(n*num))
    return row


def main():
    curves=[]
    windows=[]
    runs=[]
    initial=tools.read(out/"run-0.json")
    records=[]
    for i,p in enumerate(cfg["rules"]):
        source=out/f"run-{i}.json"
        gap=out/("interrupted.json" if i==1 else f"stopped-{i}.json")
        assert source.exists()!=gap.exists()
        if source.exists():
            record=tools.read(source)
            assert len(record["blocks"])==cfg["batches"]
        else:
            saved=tools.read(gap)
            m=len(saved["blocks"])
            assert saved["slot"]==i and 0<m<cfg["batches"]
            record=dict(slot=i,blocks=saved["blocks"],seed=cfg["seed"],name=p["name"],
                        elements=initial["elements"],batches=m,steps=cfg["buffer"]*m,updates=U*m,
                        sampled_mib=saved["resources"]["used_mib"])
        records.append(record)
    common=min(len(x["blocks"]) for x in records)
    for i,(record,p) in enumerate(zip(records,cfg["rules"],strict=True)):
        assert record["slot"]==i and record["name"]==p["name"] and record["seed"]==cfg["seed"]
        z=record["blocks"]
        assert record["updates"]==len(z)*U and record["steps"]==len(z)*cfg["buffer"]
        assert len(z)==record["batches"] and sum(record["elements"].values())==191249
        assert record["sampled_mib"]<cfg["max_mib"]
        for j,r in enumerate(z):
            assert (r["start"],r["end"])==(j,j+1)
            assert r["contacts"]<cfg["worlds"]*32 and r["constraints"]<192
            assert (r["max_grad"]>cfg["grad_cap"])==bool(r["over_limit"])
            if r["over_limit"]:assert j*U<r["first"]<=(j+1)*U
            curves.append(group(record,[r],j+1))
        spans=[(z[:1],"initial"),(z[:common],"common")]
        if len(z)>=14:
            spans.append((z[:14],"early"))
        if "evaluation" in record:
            spans.extend([(z[-14:],"late"),(z,"all")])
        for a,k in spans:
            windows.append(group(record,a,k))
        if "evaluation" not in record:
            runs.append(dict(**group(record,z,"partial"),eval_return=None,eval_ctrl=None,
                             eval_forward=None,eval_alive=None,eval_contact=None,seconds=None,
                             sampled_mib=record["sampled_mib"]))
            continue
        scores=record["evaluation"]
        assert len(scores["episode_returns"])==cfg["holdout_episodes"]
        v=mean(scores["episode_returns"])
        tools.close(v,scores["means"][0],.0001)
        runs.append(dict(**windows[-1],eval_return=v,eval_ctrl=scores["means"][2],
                         eval_forward=scores["means"][1],eval_alive=scores["means"][4],
                         eval_contact=scores["means"][3],seconds=record["training_seconds"],
                         sampled_mib=record["sampled_mib"]))
    for name,rows in (("summary",runs),("windows",windows),("batches",curves)):
        tools.write(out/(name+".csv"),rows)
    print("rollouts",len(curves),"steps",sum(x["steps"] for x in runs),
          "seconds for complete runs",sum(x["seconds"] or 0 for x in runs),
          "sampled MiB",max(x["sampled_mib"] for x in runs))

if __name__=="__main__":
    main()
