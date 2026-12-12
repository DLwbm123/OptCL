"""Check the coded moment sizes, the optimization gaps and both outcomes after all streams end."""
from itertools import product
from pathlib import Path
from statistics import mean, stdev
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from transfer_study_v104.analyze import get, write, table, contrast, recalculate


def names(cfg,setting):
    return cfg["arms"]+(cfg["rank_control"] if setting=="language" else cfg["anchors"])


def response_size(t,setting,arm):
    dimensions = [1536]*16 if setting=="language" else [3]+[64]*6+[128]*5+[256]*5+[512]*3
    return sum(8*(1+min(t,9)*d*min(8,d)*(arm!="isotropic")) for d in dimensions)


def probe(audit,final):
    prev,post=audit["proposal"],audit["accepted"]
    assert len(prev)==len(post)==len(final)
    assert all(v["seen"]==w["seen"] for v,w in zip(post,final))
    item={}
    for key in ("seen","nll","local_nll","cross","restricted"):
        if key in prev[0]:
            d=[w[key]-v[key] for v,w in zip(prev,post)]
            item["old_"+key]=mean(d[:-1])
            item["new_"+key]=d[-1]
    return item


def collect(folder,cfg,setting):
    args=cfg[setting]
    language=setting=="language"
    heads=("raw",) if language else ("raw","unit","within")
    ids=150 if language else 100
    runs,checks,probes,scores=[],[],[],{}
    for order,seed in cfg["pairs"]:
        groups=np.random.default_rng(order).permutation(ids).reshape(10,-1).tolist()
        first=None
        for arm in names(cfg,setting):
            data=get(folder/f"{setting}-{seed}-{arm}.json")
            assert (data["order"],data["seed"],data["arm"],data["split"])==(order,seed,arm,"development")
            assert data["classes"]==groups and data["steps"]==args["steps"]
            assert data["train_per_task"]==args["train"] and data["eval_per_task"]==args["dev"]
            stages=data["stages"]
            assert len(stages)==10 and set(data["matrices"])==set(data["endpoints"])==set(heads)
            if arm not in cfg["anchors"]:
                assert data["setting"]==setting and data["trainable"]==args["trainable"]
                initial=data["matrices"]["raw"][0]
                first=first or initial
                assert initial==first
            for t,d in enumerate(stages,1):
                assert d["train"]>0 and d["evaluate"]>0 and d["peak"]>0
                if arm in ("balanced","equal","isotropic","truncate"):
                    assert d["retained"]==response_size(t,setting,arm)
                    assert len(d["checks"])==(args["epochs"] if t>1 else 0)
                    if t>1:
                        for ep,r in enumerate(d["checks"],1):
                            assert np.all(np.isfinite(list(r.values())))
                            assert "dual" in r and r["unchanged"]==0
                            assert abs(max(r["old"],r["new"])-r["worst"])<1e-10
                            if arm=="balanced":
                                checks.append(dict(order=order,seed=seed,stage=t,epoch=ep,**r))
                        if arm=="balanced":
                            z=probe(d["audit"],data["matrices"]["raw"][t-1])
                            probes.append(dict(order=order,seed=seed,stage=t,**z))
                else:
                    assert len(d["checks"])==(0 if arm=="base" else args["epochs"])
            for head in heads:
                values=data["matrices"][head]
                result=recalculate(values)
                assert all(abs(v-data["endpoints"][head][k])<=1e-8 for k,v in result.items())
                if language:
                    for row in values:
                        for v in row:
                            assert v["nll"]>=0 and v["seen"]<=v["restricted"]+1e-8
                            assert v["restricted"]<=v["within"]+1e-8
                            assert v["outside"]+v["future"]<=v["cross"]+1e-8
                    for key in ("nll","restricted","outside","future"):
                        result[key]=mean(v[key] for v in values[-1])
                scores.setdefault((arm,head),[]).append(result)
                runs.append(dict(order=order,seed=seed,arm=arm,head=head,**result,
                    seconds=sum(x["train"] for x in stages),control=sum(x.get("control",0) for x in stages),
                    mib=max(x["retained"]+x.get("standby",0) for x in stages[:-1])/2**20,
                    peak_mib=max(x["peak"] for x in stages)/2**20))
    assert len(checks)==len(cfg["pairs"])*9*args["epochs"] and len(probes)==len(cfg["pairs"])*9
    return runs,checks,probes,scores


def numerical(checks,language):
    def avg(k):
        return mean(r[k] for r in checks)
    out=dict(solves=len(checks),ties=sum(r["bridge"] for r in checks),
             max_gap=max(abs(r["gap"]) for r in checks),max_rounding=max(r["rounding"] for r in checks),
             stored_gap=max(abs(r["worst"]-r["dual"]) for r in checks),
             price=avg("price"),min_price=min(r["price"] for r in checks),
             max_price=max(r["price"] for r in checks),old=avg("old"),new=avg("new"),
             worst=avg("worst"),fixed_saving=avg("fixed")-avg("worst"),
             post_saving=avg("post")-avg("worst"),rank_cost=avg("worst")-avg("relaxed"),
             min_rank_cost=min(r["worst"]-r["relaxed"] for r in checks),
             excess=max(r["worst"]-min(r["fixed"],r["post"],1.) for r in checks),
             max_cost=max(r["worst"] for r in checks))
    ok=(out["max_gap"]<=2e-6 and out["max_rounding"]<=.001 and out["stored_gap"]<=.001
        and out["excess"]<=.001 and out["min_rank_cost"]>=-.001 and out["fixed_saving"]>0
        and (out["post_saving"]>0 if language else out["max_cost"]<=.251))
    return out,ok


def evaluate(root):
    folder=root/"results"
    cfg=get(root/"lock.json")
    assert cfg==get(folder/"lock.json")
    expected={f"{s}-{seed}-{arm}.json" for s in ("vision","language") for _,seed in cfg["pairs"]
              for arm in names(cfg,s)}
    assert expected=={x.name for x in folder.glob("*-??????-*.json")}
    assert all(len(get(folder/n)["stages"])==10 for n in expected)
    notes=["# 有限矩阵响应的共同折衷","",
           "各列取十任务流的均值，AP 后为样本标准差。原始训练头或完整词表是主指标。"
           "AF 与差值用百分点，分类精度用百分数。状态为原始输出所需的额外跨任务数值状态，"
           "不含单独的统计分类器。时间含训练和图像统计读出构建，扣除评价与独立盲测。",""]
    decision={}
    for setting in ("vision","language"):
        language=setting=="language"
        runs,checks,probes,scores=collect(folder,cfg,setting)
        stats,valid=numerical(checks,language)
        paired={}
        label="Qwen2.5-1.5B 与 CLINC150" if language else "ResNet-18 与 CIFAR-100"
        notes += ["## "+label,"","|规则|读出|AP ± SD|AF|AAA|当前|旧九组|末组|训练 s|校正 s|状态 MiB|峰值 MiB|",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for (arm,h),rows in sorted(scores.items(),key=lambda x:(x[0][1]!="raw",x[0][1])):
            items=[r for r in runs if (r["arm"],r["head"])==(arm,h)]
            cols=[f"{mean(v['acc'] for v in rows):.2f} ± {stdev(v['acc'] for v in rows):.2f}"]
            cols.extend(f"{mean(v[k] for v in items):.2f}" for k in
                        ("af","aaa","plasticity","old","last","seconds"))
            cols.append("—" if arm in cfg["anchors"] else f"{mean(v['control'] for v in items):.2f}")
            cols.extend(f"{max(v[k] for v in items):.2f}" for k in ("mib","peak_mib"))
            notes.append("|"+arm+"|"+h+"|"+"|".join(cols)+"|")
            if arm!="balanced":
                paired[arm+"/"+h]=contrast(scores,"balanced",arm,h)
        notes+=["","balanced 减去同读出的其他方案，列逐项配对 t 95% 区间。","",
                "|对照|AP 差 [95% CI]|AAA 差|AF 差|当前差|旧组差|末组差|","|---|---:|---:|---:|---:|---:|---:|"]
        for name,d in paired.items():
            a,lo,hi=d["acc"]
            notes.append(f"|{name}|{a:+.2f} [{lo:+.2f}, {hi:+.2f}]|"+
                         "|".join(f"{d[k][0]:+.2f}" for k in ("aaa","af","plasticity","old","last"))+"|")
        notes+=[""]
        if language:
            notes+=["|规则|已见代码内 AP|非代码输出 %|末轮平均 NLL|","|---|---:|---:|---:|"]
            for (arm,h),records in scores.items():
                notes.append("|"+arm+"|"+"|".join(f"{mean(r[k] for r in records):.3f}"
                                                  for k in ("restricted","outside","nll"))+"|")
            notes+=[""]
        base={k:v[0] for k,v in paired["base/raw"].items()}
        adequate=(base["acc"]>=1 and base["aaa"]>0 and base["old"]>=1 and base["af"]<=-.5
                  and min(base["last"],base["plasticity"])>=-1)
        positive={arm:all(paired[arm+"/raw"][k][0]>0 for k in ("acc","aaa"))
                  for arm in names(cfg,setting) if arm not in ("balanced","base")}
        avg={k:mean(v[k] for v in probes) for k in probes[0] if k not in ("seed","order","stage")}
        controls=["equal","isotropic","robust"]+(["truncate"] if language else [])
        passing=valid and adequate and all(positive[a] for a in controls)
        if cfg["confirm"]:
            passing=passing and paired["base/raw"]["acc"][1]>0.
        decision[setting]=dict(numerical=valid,base=adequate,controls=positive,qualifies=passing,
                               immediate=avg["old_seen"]>0 and avg["old_nll"]<0.,
                               stats=stats,counterfactual=avg,base_difference=base)
        write(folder/(setting+"_paired.json"),paired)
        for label,rows in (("individual",runs),("checks",checks),("probes",probes)):
            table(folder/(setting+"_"+label+".csv"),rows)
    decision["qualifies"]=all(d["qualifies"] for d in decision.values())
    decision["immediate"]=all(decision[s]["immediate"] for s in ("vision","language"))
    write(folder/"decision.json",decision)
    (folder/"tables.md").write_text("\n".join(notes).strip()+"\n")
    print(json.dumps(decision,indent=2))


if __name__=="__main__":
    evaluate(ROOT)
