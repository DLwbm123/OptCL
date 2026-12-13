"""Loss changes and actual classifications at matched long-term states."""
from pathlib import Path
import sys
import csv
import json
import math
from statistics import mean

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from cifar100_geometry_v94.analyze import read,readall,keys,interval

MODES=("move","stopped","plain","equal","mirror")


def inspect(folder,cfg):
    rows=[]
    for order,seed in cfg["pairs"]:
        data={arm:read(folder/f"{seed}-{arm}.json") for arm in ("dual",*MODES)}
        reference=data["dual"]
        for arm in MODES:
            item=data[arm]
            assert all(m[0]==reference["matrices"][k][0] for k,m in item["matrices"].items())
            for t,(x,y) in enumerate(zip(item["stages"],reference["stages"])):
                assert len(x["checks"])==len(y["checks"])==15
                assert all({k:v for k,v in a.items() if k!="deploy"}==b
                           for a,b in zip(x["checks"],y["checks"]))
                if not t:
                    continue
                r=x["checks"][-1]["deploy"]
                ref=data["move"]["stages"][t]["checks"][-1]["deploy"]
                assert r["prediction_start"]==ref["prediction_start"]
                assert r["before"][1]==ref["before"][1]
                mode="plain" if arm=="plain" else "move"
                assert abs(r["before"][0]-r["prediction_start"][mode])<1.e-9
                assert abs(r["after"][0]-r["prediction_end"][mode])<1.e-9
                if arm=="mirror":
                    assert r["tries"]==ref["tries"] and r["accepted"]==ref["accepted"]
                assert 1<=len(r["tries"])<=4
                assert r["accepted"] in (0,len(r["tries"]))
                assert r["accepted"] or (r["before"]==r["after"] and r["angle_step"]==0.)
                if arm!="mirror" and r["accepted"]:
                    assert all(a<b for a,b in zip(r["after"],r["before"]))
                record=r["tries"][-1]
                all_tries=r["tries"]+([r["mirror"]] if "mirror" in r else [])
                pair=dict(order=order,seed=seed,task=t+1,arm=arm,
                          chosen=r["accepted"],attempts=len(r["tries"]),weight=record["weight"],
                          before_old=r["before"][0],before_new=r["before"][1],
                          old_drop=r["before"][0]-r["after"][0],new_drop=r["before"][1]-r["after"][1],
                          proposed_old=record["predicted_old"],proposed_new=record["predicted_new"],
                          motion=r["angle_step"],mirror_error=abs(r["angle_step"]-ref["angle_step"]) if arm=="mirror" else 0.,
                          mismatch=r["vjp_mismatch"],radius=max(u["radius"] for u in all_tries),
                          rounding=max(u["rounding"] for u in all_tries),
                          gap=max(abs(u["gap"]) for u in r["tries"]),
                          min_bound=min(u["objective"] for u in r["tries"]),
                          min_slack=min(u["cosine"]-math.sqrt(1.-u["tau"]**2) for u in r["tries"]))
                for mode in ("plain","move"):
                    pair[mode+"_prediction"]=r["prediction_end"][mode]-r["prediction_start"][mode]
                for category in ("old","current"):
                    pair["actual_"+category]=x["heldout"][category]-y["heldout"][category]
                if not r["accepted"]:
                    assert x["heldout"]==y["heldout"]
                for h in ("within","raw","linear"):
                    new,old=[u["matrices"][h][t] for u in (item,reference)]
                    delta=[a["seen"]-b["seen"] for a,b in zip(new,old)]
                    if not r["accepted"]:
                        assert new==old
                    pair[h+"_new"]=delta[-1]
                    pair[h+"_old"]=mean(delta[:-1])
                    pair[h+"_ap"]=mean(delta)
                assert pair["arm"] in MODES
                assert all(math.isfinite(v) for k,v in pair.items() if k!="arm")
                rows.append(pair)
    assert len(rows)==9*len(cfg["pairs"])*len(MODES)
    with (folder/"probes.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    stats={}
    for arm in MODES:
        q=[v for v in rows if v["arm"]==arm]
        pos=[v for v in q if v["chosen"]]
        r=dict(probes=len(q),accepted=len(pos),both=sum(v["old_drop"]>0 and v["new_drop"]>0 for v in q),
               accepted_first=sum(v["chosen"]==1 for v in q),
               wins=sum(v["within_ap"]>0 for v in q),joint_wins=sum(
                   v["within_old"]>0 and v["within_new"]>0 for v in q))
        for k in ("old_drop","new_drop","weight","motion","within_new","within_old","within_ap","raw_ap","linear_ap"):
            r[k]=mean(v[k] for v in q)
        for k in ("mismatch","gap","mirror_error","rounding","radius"):
            r[k]=max(v[k] for v in q)
        for k in ("min_bound","min_slack"):
            r[k]=min(v[k] for v in q)
        for key in ("actual_old","actual_current","plain_prediction","move_prediction"):
            r[key]=mean(v[key] for v in q)
        for mode in ("plain","move"):
            r[mode+"_sign"]=sum(v[mode+"_prediction"]*v["actual_old"]>0 for v in pos)
            r[mode+"_mae"]=mean(abs(v[mode+"_prediction"]-v["actual_old"]) for v in q)
        r["old_loss_wins"]=sum(v["actual_old"]<0. for v in pos)
        r["new_held"]=sum(v["within_new"]>=0. for v in pos)
        stats[arm]=r
    return stats


def evaluate(root):
    cfg=read(root/"lock.json")
    data=root/"results"
    assert cfg["frozen"] and cfg==read(data/"lock.json")
    assert {f"{s}-{a}.json" for _,s in cfg["pairs"] for a in cfg["arms"]}=={
        f.name for f in data.glob("??????-*.json")}
    m,_=readall(root,cfg)
    stats=inspect(data,cfg)
    a=cfg["primary"]+"/"+cfg["head"]
    def diff(l,r):
        out={}
        for k in keys:
            values=[x[k]-y[k] for x,y in zip(m[l],m[r])]
            out[k]=dict(mean_ci=interval(values),positive=sum(x>0 for x in values),delta=values)
        return out
    pairs={k:diff(a,k) for k in m if k!=a}
    for h in ("raw","linear"):
        pairs["matched "+h]=diff("move/"+h,"dual/"+h)
    def val(name,k="acc",i=0):
        return pairs[name][k]["mean_ci"][i]
    def full(k):
        return val("dual/within",k)
    r=stats["move"]
    numerical=(r["mismatch"]==0 and r["gap"]<=1.e-7 and r["radius"]<=1.e-7 and r["min_bound"]>=-1.e-7
               and r["min_slack"]>=-1.e-7 and r["rounding"]<1.e-3 and stats["mirror"]["mirror_error"]<1.e-3)
    functional=r["accepted"]>r["probes"]/2 and r["accepted"]==r["both"]
    prior=stats["plain"]
    predictive=(prior["accepted"]>prior["probes"]/2 and prior["move_sign"]*3>=prior["accepted"]*2 and
                prior["move_mae"]<prior["plain_mae"] and prior["move_sign"]>prior["plain_sign"])
    effect=(2*r["old_loss_wins"]>=r["accepted"]>0 and 2*r["new_held"]>=r["accepted"])
    accurate=full("acc")>=.5 and full("aaa")>0 and min(full("last"),full("plasticity"))>=-1.
    learning=min(full("acc"),full("aaa"))>=-.3 and full("last")>=2 and full("plasticity")>=.5
    safety=min(val("matched raw"),val("matched linear"))>=-.5
    baseline=(val("adam/raw")>=2 and val("adam/raw","aaa")>0 and val("adam/raw","old")>=2 and
              val("frozen/within")>=2 and val("frozen/within","aaa")>0)
    plastic=min(val("adam/raw",k) for k in ("last","plasticity"))>=-1.
    effects={x:all(val(x+"/within",k)>0 for k in ("acc","aaa"))
             for x in ("mirror","equal","stopped","plain","offline","block")}
    passes=numerical and functional and predictive and effect and effects["plain"] and effects["stopped"] and effects["mirror"] and (accurate or learning) and safety and baseline and plastic
    if cfg["confirm"]:
        passes=passes and ((cfg["accurate"] and accurate and val("dual/within","acc",1)>0)
                            or (cfg["learning"] and learning and val("dual/within","last",1)>0))
    decision=dict(numerical=numerical,functional=functional,predictive=predictive,effect=effect,accurate=accurate,learning=learning,safety=safety,
                  baseline=baseline,plasticity=plastic,effects=effects,qualifies=passes)
    cost={}
    for name in cfg["arms"]:
        runs=[read(data/f"{seed}-{name}.json")["stages"] for _,seed in cfg["pairs"]]
        cost[name]=dict(seconds=mean(sum(s["train"] for s in r) for r in runs),
                        peak_mib=max(s["peak"] for r in runs for s in r)/2**20)
    for key,obj in (("cost",cost),("decision",decision),("geometry",stats),("paired",pairs)):
        (data/(key+".json")).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    print(decision)
    print(stats["move"])


if __name__=="__main__":
    evaluate(HERE)
