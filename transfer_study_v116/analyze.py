"""Inspect the per-step budgets and both settings after the last stream completes."""
from pathlib import Path
from statistics import mean, stdev
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from transfer_study_v104.analyze import get, write, table, contrast, recalculate
from transfer_study_v104.loss_trace import readout


def names(cfg,setting):
    return cfg["arms"]+(cfg["rank_control"] if setting=="language" else cfg["anchors"])


def response_size(t,setting):
    if setting=="language":
        shapes=[(1536,1536),(256,1536)]*8
    else:
        shapes=[(64,3*7*7)]+[(64,576)]*4
        for m in (128,256,512):
            shapes+=[(m,9*m//2),(m,m//2)]+[(m,9*m)]*3
    keys=min(t,9)*(15 if setting=="language" else 10)
    return 4*sum(n*min(n,keys) for _,n in shapes)


def probe(matrix,t,row):
    # t is one based. Check all groups, then take only the immediately preceding one.
    assert len(row)==t and t>=2
    for x in row:
        assert 0<=x["seen"]<=x["within"]<=100 and 0<=x["cross"]<=100-x["seen"]+1.e-8
        assert np.isfinite(x["nll"]) and x["nll"]>=0
    a,b,c=matrix[t-2][-1],row[-2],matrix[t-1][-2]
    record=dict(early_nll=b["nll"],new_first=row[-1]["seen"])
    for k in ("seen","within","cross"):
        record["before_"+k]=a[k]
        record["early_"+k]=b[k]
        record["later_"+k]=c[k]
        record["early_change_"+k]=b[k]-a[k]
        record["later_change_"+k]=c[k]-a[k]
    return record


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
                if arm in cfg["anchors"]:
                    assert len(d["checks"])==args["epochs"]
                    continue
                active=arm!="base"
                historic=active and t>1
                assert d["retained"]==(response_size(t,setting) if active else 0)
                assert len(d["checks"])==(args["epochs"] if historic else 0)
                assert d["updates"]==(args["steps"] if historic else 0)
                memory=d["remember"]
                if active and t<10:
                    assert 0<=memory["minimum"]<=memory["coverage"]+1e-5<=1.0001
                else:
                    assert not memory
                if t==1:
                    assert d["probe"] is None
                    continue
                z=probe(data["matrices"]["raw"],t,d["probe"])
                previous=stages[t-2]["remember"]
                probes.append(dict(order=order,seed=seed,arm=arm,stage=t,
                                   coverage=previous.get("coverage",None),**z))
                for ep,r in enumerate(d["checks"],1):
                    assert np.all(np.isfinite(list(r.values())))
                    assert 0<=r["root"]<=1 and 0<=r["radius"] and r["correction"]>=0
                    assert "action_after" not in r or language
                    checks.append(dict(order=order,seed=seed,arm=arm,stage=t,epoch=ep,**r))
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
                    seconds=sum(x["train"] for x in stages),
                    mib=max(x["retained"]+x.get("standby",0) for x in stages[:-1])/2**20,
                    peak_mib=max(x["peak"] for x in stages)/2**20))
    n=len(names(cfg,setting))-(0 if language else len(cfg["anchors"]))
    assert len(checks)==len(cfg["pairs"])*9*args["epochs"]*(n-1) and len(probes)==len(cfg["pairs"])*9*n
    return runs,checks,probes,scores


def statistics_for(checks,probes,arm):
    items=[r for r in checks if r["arm"]==arm]
    obs=[r for r in probes if r["arm"]==arm]
    summary={k:mean(x[k] for x in obs) for k in ("before_seen","early_seen","later_seen",
            "early_change_seen","later_change_seen","early_within","early_nll","new_first")}
    if not items:
        assert arm=="base"
        return summary
    ans=dict(**summary,audits=len(items),coverage=mean(x["coverage"] for x in obs),
             gain_error=max(v["gain_error"] for v in items),radius=max(v["radius"] for v in items),
             slack=min(v["slack"] for v in items),rounding=max(v["rounding"] for v in items),
             flexibility=mean(v["flexible"] for v in items),minimum=min(v["flexible"] for v in items),
             correction=mean(v["correction"] for v in items),improved=mean(v["improvement"] for v in items),
             active=sum(v["root"]<1. for v in items),uphill=sum(v["alignment"]>0 for v in items),
             blocked=sum(v["blocked"] for v in items),bound=min(v["leftover"]-v["lower"] for v in items),
             floor=mean(v["lower"] for v in items),leftover=mean(v["leftover"] for v in items))
    if "action_before" in items[0]:
        def total(k):
            return sum(v[k] for v in items)
        ans.update(tangent_ratio=total("tangent_after")/total("tangent_before"),
                   actual_ratio=total("action_after")/total("action_before"),
                   quadratic_ratio=total("quadratic")/total("action_after"),
                   action_lower=sum(v["action_after"]<v["action_before"] for v in items))
    return ans


def summarize(notes,stats,traces):
    notes.extend(["|规则|学完本组|下一组一轮后|下一组学完|最终旧九组|一轮后组内|最终组内|一轮后旧组 NLL|一轮后新组|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for name,row in stats.items():
        final=[v for v in traces if v["arm"]==name and v["when"]=="final"]
        vals=[row["before_seen"],row["early_seen"],row["later_seen"],mean(v["seen"] for v in final),
              row["early_within"],mean(v["within"] for v in final),row["early_nll"],row["new_first"]]
        notes.append("|"+name+"|"+"|".join(f"{v:.2f}" for v in vals)+"|")
    notes.extend(["","|规则|复核数|键覆盖 %|最大一阶差|最大半径比|最小余量|平均校正比|全局代价优势|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for name,v in stats.items():
        if name=="base":
            continue
        notes.append(f"|{name}|{v['audits']}|{100*v['coverage']:.2f}|{v['gain_error']:.3g}|"
                     f"{v['radius']:.6f}|{v['slack']:.3g}|{v['correction']:.4f}|{v['flexibility']:.5f}|")
    notes.append("")
    if "actual_ratio" in stats["joint"]:
        notes.extend(["|规则|切线能量比|实际乘积能量比|二次项与实值能量比|实际能量降低次数|",
                      "|---|---:|---:|---:|---:|"])
        for name,v in stats.items():
            if name=="base":
                continue
            notes.append(f"|{name}|{v['tangent_ratio']:.5f}|{v['actual_ratio']:.5f}|"
                         f"{v['quadratic_ratio']:.5f}|{v['action_lower']} / {v['audits']}|")
        notes.append("")


def evaluate(root):
    folder=root/"results"
    cfg=get(root/"lock.json")
    assert cfg==get(folder/"lock.json")
    expected={f"{s}-{seed}-{arm}.json" for s in ("vision","language") for _,seed in cfg["pairs"]
              for arm in names(cfg,s)}
    assert expected=={x.name for x in folder.glob("*-??????-*.json")}
    assert all(len(get(folder/n)["stages"])==10 for n in expected)
    notes=["# 保留基础更新一阶作用时的旧新学习","",
           "各列取十任务流的均值，AP 后为样本标准差。原始训练头或完整词表是主指标。"
           "AF 与差值用百分点，分类精度用百分数。状态为原始输出所需的额外跨任务数值状态，"
           "不含单独的统计分类器。时间含训练、写回、历史更新和图像统计读出，扣除评价和早期探针。下一组一轮后的结果取前九组逐组平均。",""]
    decision={}
    for setting in ("vision","language"):
        language=setting=="language"
        runs,checks,probes,scores=collect(folder,cfg,setting)
        direct=[a for a in names(cfg,setting) if a not in cfg["anchors"]]
        stats={a:statistics_for(checks,probes,a) for a in direct}
        traces=[entry for a in names(cfg,setting) for _,seed in cfg["pairs"] for entry in readout(folder,setting,seed,a)]
        table(folder/(setting+"_trace.csv"),traces)
        paired={}
        label="Qwen2.5-1.5B 与 CLINC150" if language else "ResNet-18 与 CIFAR-100"
        notes += ["## "+label,"","|规则|读出|AP ± SD|AF|AAA|当前|旧九组|末组|训练 s|状态 MiB|峰值 MiB|",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for (arm,h),rows in sorted(scores.items(),key=lambda x:(x[0][1]!="raw",x[0][1])):
            items=[r for r in runs if (r["arm"],r["head"])==(arm,h)]
            cols=[f"{mean(v['acc'] for v in rows):.2f} ± {stdev(v['acc'] for v in rows):.2f}"]
            cols.extend(f"{mean(v[k] for v in items):.2f}" for k in
                        ("af","aaa","plasticity","old","last","seconds"))
            cols.extend(f"{max(v[k] for v in items):.2f}" for k in ("mib","peak_mib"))
            notes.append("|"+arm+"|"+h+"|"+"|".join(cols)+"|")
            if arm!="joint":
                paired[arm+"/"+h]=contrast(scores,"joint",arm,h)
        notes+=["","joint 减去同读出的其他方案，列逐项配对 t 95% 区间。","",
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
        summarize(notes,stats,traces)
        core=stats["joint"]
        valid=(core["coverage"]>.999 and core["coverage"]>stats["random"]["coverage"]
               and core["correction"]>0 and core["gain_error"]<=.005 and core["radius"]<=1.005
               and core["rounding"]<=.005 and min(core["slack"],core["bound"])>=-.01 and core["improved"]>0
               and core["flexibility"]>0 and core["minimum"]>=-1.e-5)
        acts=(not language or core["actual_ratio"]<1.)
        base={k:v[0] for k,v in paired["base/raw"].items()}
        adequate=(base["acc"]>=1 and base["aaa"]>0 and base["old"]>=1 and base["af"]<=-.5
                  and min(base["last"],base["plasticity"])>=-1)
        positive={arm:all(paired[arm+"/raw"][k][0]>0 for k in ("acc","aaa"))
                  for arm in names(cfg,setting) if arm not in ("joint","base")}
        preservation=(core["later_change_seen"]>stats["base"]["later_change_seen"] and
                      core["later_seen"]>stats["base"]["later_seen"])
        controls=["local","random","step","free"]+(["factor"] if language else [])
        passing=valid and acts and adequate and preservation and all(positive[a] for a in controls)
        if cfg["confirm"]:
            passing=passing and paired["base/raw"]["acc"][1]>0.
        decision[setting]=dict(numerical=valid,base=adequate,controls=positive,qualifies=passing,
                               preservation=preservation,actual=acts,stats=stats,base_difference=base)
        write(folder/(setting+"_paired.json"),paired)
        for label,rows in (("individual",runs),("checks",checks),("probes",probes)):
            table(folder/(setting+"_"+label+".csv"),rows)
    decision["qualifies"]=all(d["qualifies"] for d in decision.values())
    write(folder/"decision.json",decision)
    (folder/"tables.md").write_text("\n".join(notes).strip()+"\n")
    print(json.dumps({k:{a:b for a,b in v.items() if a!="stats"} if isinstance(v,dict)
                      else v for k,v in decision.items()},indent=2))


if __name__=="__main__":
    evaluate(ROOT)
