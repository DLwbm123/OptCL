"""Recompute the five precommitted tests from aggregate records only."""
from pathlib import Path
import csv
import json
import math
from statistics import mean

here = Path(__file__).resolve().parent
out = here/"results"
cfg = json.loads((here/"lock.json").read_text())
assert cfg["frozen"] and cfg["split"]=="development"
assert {p.name for p in out.glob("pair-*.json")} == {f"pair-{i}.json" for i in range(1,6)}
gate = cfg["thresholds"]


def audit(key,num):
    r = json.loads((out/f"pair-{num}.json").read_text())
    assert r["setting"]==key
    assert all(r[k]==cfg[k] for k in ("order","seed","split"))
    assert r["steps"]==[cfg[key if key in cfg else "vision"]["steps"]]*2
    a = r["audit"]
    assert a["memory_bytes"]==(a["shared"]+a["comp"])*4*cfg["groups"]
    assert 1<=a["basis"]<=cfg["groups"]+2
    scores,act = r["scores"],a["actions"]
    assert set(scores)==set(act)==set(cfg["arms"])
    assert 0<=r["initial"]<=100
    assert act["matched"]["v"][0]==act["joint"]["v"][0]
    assert max(map(abs,act["base"]["v"]))==0
    assert act["base"]["current"]==0
    rows=[]
    for arm in cfg["arms"]:
        info = act[arm]
        old,new = scores[arm]
        assert 0<=old<=100 and 0<=new<=100
        v = info["v"]
        assert len(v)==1+a["basis"] and 0<=v[0]<=1+1e-8 and max(map(abs,v[1:]))<=.5000001
        assert all(math.isfinite(x) for x in [*v,info["history"],info["current"],info["proxy"]])
        if arm in ("protected","matched"):
            assert max(map(abs,v[1:]))==0
        if arm=="scale":
            assert all(x==0 for x in v[2:])
        price = cfg["penalty"]*sum(b*b for b in v[1:])
        assert abs(info["price"]-price)<1e-7
        assert abs(info["cost"]-info["current"]-info["history"]-price)<1e-6
        if arm in ("protected","scale","joint"):
            costs=info["trial_costs"]
            assert info["kkt"]<1e-6 and len(costs)==len(cfg["halves"])
            assert abs(min(costs)-info["cost"])<1e-7
            assert abs(costs[-1]-act["base"]["cost"])<1e-6
            factor=cfg["halves"][costs.index(min(costs))]
            expanded=info["proposed"]+[0.]*(len(v)-len(info["proposed"]))
            assert all(abs(x-factor*y)<1e-7 for x,y in zip(v,expanded))
        rows.append(dict(setting=key,arm=arm,initial=r["initial"],old=old,new=new,
                         average=(old+new)/2,forget=r["initial"]-old,
                         rollback=v[0],comp_relative=math.sqrt(sum(b*b for b in v[1:])),
                         current_cost=info["current"],history_cost=info["history"],
                         estimated=info["proxy"],actual_panel_objective=info["cost"]))
    delta={}
    for arm in ("base","protected","matched","scale"):
        p,q=scores["joint"],scores[arm]
        delta[arm]=dict(old=p[0]-q[0],new=p[1]-q[1],average=mean(p)-mean(q))
    b=delta["base"]
    passed={k:b[k]>=gate[k] for k in ("old","new")}
    passed["mean"]=b["average"]>=gate["mean"]
    for k in ("matched","protected","scale"):
        passed[k]=delta[k]["average"]>=gate["compensation"]
    return rows,dict(delta=delta,checks=passed,qualifies=all(passed.values()),
                     seconds=r["seconds"],controller_seconds=r["controller_seconds"],
                     history_mib=a["memory_bytes"]/2**20,peak_mib=r["peak_mib"])


def main():
    entries,results=[],{}
    for i,key in enumerate(cfg["settings"],1):
        rows,d=audit(key,i)
        entries+=rows
        results[key]=d
        print(key,d["qualifies"],[k for k,v in d["checks"].items() if not v])
    with (out/"summary.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,list(entries[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(entries)
    decision=dict(results=results,all_pass=all(z["qualifies"] for z in results.values()))
    (out/"decision.json").write_text(json.dumps(decision,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
