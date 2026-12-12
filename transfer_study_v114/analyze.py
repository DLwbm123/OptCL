"""Audit the margin guard and the same-proposal counterfactual only after all trials exit."""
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


def probe(audit,final):
    proposal,accepted,matched=[audit[k] for k in ("proposal","accepted","matched")]
    assert len(proposal)==len(accepted)==len(matched)==len(final)
    assert all(x["seen"]==y["seen"] for x,y in zip(accepted,final))
    rec={k:audit[k] for k in ("matched_missed","matched_lost","accepted_panel","matched_panel")}
    for label,data in (("proposal",proposal),("accepted",accepted),("matched",matched)):
        for v in data:
            assert 0<=v["seen"]<=v["within"]<=100 and v["nll"]>=0
        for key in ("seen","within","cross","nll"):
            rec[label+"_new_"+key]=data[-1][key]
            rec[label+"_old_"+key]=mean(v[key] for v in data[:-1])
    return rec


def review(c,arm,n,budget):
    a=c["coefficients"]
    assert len(a)==n and all(0.<=t<=1. for t in a)
    assert 0<c["protected"]<=c["panel"]==120
    assert 0<=c["lost"]<=c["missed"]<=c["protected"]
    assert c["mean_gap"]>=-1.e-10
    if arm!="average":
        assert c["missed"]==0 and c["worst"]>=0.
    assert 0.<=c["relative_energy"]<=1.0000001
    assert abs(c["relative_energy"]-c["matched"]**2)<=1.e-7
    assert c["shift"] in (0.,.5,.75,.875,.9375,1.)
    cuts=c["cuts"]
    assert 0<=len(cuts)<=budget and c["backward"]==(0 if arm=="scalar" else len(cuts))
    assert c["forward"]>=len(cuts)+3
    item={k:v for k,v in c.items() if k not in ("cuts","coefficients")}
    item.update({"a"+str(i):s for i,s in enumerate(a)})
    def high(k):
        return max([0.,*(r[k] for r in cuts)])
    def low(k):
        return min([0.,*(r[k] for r in cuts)])
    if arm=="scalar":
        assert len(set(a))==1
        cuts=[]
    item.update(dual_gap=high("dual_gap"),infeasible=high("infeasible"),
                secant=high("mismatch"),excluded=sum(v["tangent_excluded"] for v in cuts),
                separation=low("separation"),increase=low("increase"),
                movement_gap=low("movement_gap"))
    assert np.isfinite(list(item.values())).all()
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
                if arm in cfg["anchors"]:
                    assert len(d["checks"])==args["epochs"]
                    continue
                assert d["retained"]==0
                assert len(d["checks"])==int(arm!="base" and t>1)
                if d["checks"]:
                    obs=review(d["checks"][0],arm,8 if language else 9,cfg["max_cuts"])
                    checks.append(dict(order=order,seed=seed,stage=t,arm=arm,**obs))
                    if arm==cfg["primary"]:
                        v=probe(d["audit"],data["matrices"]["raw"][t-1])
                        assert obs["protected"]<=v["accepted_panel"]<=120
                        assert 0<=v["matched_lost"]<=v["matched_missed"]<=obs["protected"]
                        probes.append(dict(order=order,seed=seed,stage=t,**v))
                    else:
                        assert not d["audit"]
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
                    control=sum(x.get("control",0.) for x in stages),seconds=sum(x["train"] for x in stages),
                    mib=max(x["retained"]+x.get("standby",0) for x in stages[:-1])/2**20,
                    peak_mib=max(x["peak"] for x in stages)/2**20))
    assert len(probes)==len(cfg["pairs"])*9
    assert len(checks)==len(probes)*(len(cfg["arms"])-1)
    return runs,checks,probes,scores


def statistics_for(checks,arm):
    rows=[r for r in checks if r["arm"]==arm]
    stats={k:mean(v[k] for v in rows) for k in
           ("relative_energy","matched","scalar_excess","missed","lost","forward","backward")}
    for k in ("dual_gap","infeasible","secant","telescoping"):
        stats[k]=max(r[k] for r in rows)
    for k in ("separation","increase","movement_gap","worst"):
        stats[k]=min(r[k] for r in rows)
    stats.update(protected=sum(r["protected"] for r in rows),count=len(rows),
                 returned=sum(r["shift"]==1 for r in rows),planes=sum(r["backward"] for r in rows),
                 separated=sum(r["scalar_excess"]>1.e-7 for r in rows),
                 excluded=sum(r["excluded"] for r in rows),
                 fallback=sum(r["shift"]>0 for r in rows))
    return stats


def summarize(notes,stats,probes):
    notes.extend(["|规则|保护例数|平均未达标|平均丢失|相对代价|向完整提议回退次数¹|原提议次数|前向均数|反向均数|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for name,r in stats.items():
        notes.append(f"|{name}|{r['protected']}|{r['missed']:.2f}|{r['lost']:.2f}|"
                     f"{r['relative_energy']:.4f}|{r['fallback']}|{r['returned']}|"
                     f"{r['forward']:.2f}|{r['backward']:.2f}|")
    notes.extend(["","¹ 回退指从二次规划解向完整提议靠近。相对代价在各自度量下计算，跨度量不能直接比较。"
                  "严格正余量的当前训练样本为保护对象。average 只约束整体均值。","",
                  "|同一提议|旧组准确率|当前准确率|旧组 NLL|当前 NLL|",
                  "|---|---:|---:|---:|---:|"])
    z={k:mean(v[k] for v in probes) for k in probes[0] if k not in ("seed","order","stage")}
    z["scalar_failures"]=sum(v["matched_missed"]>0 for v in probes)
    z["old_improved"]=sum(v["accepted_old_seen"]>v["proposal_old_seen"] for v in probes)
    for s in ("proposal","accepted","matched"):
        notes.append("|"+s+"|"+"|".join(f"{z[s+'_'+k]:.2f}" for k in
                                       ("old_seen","new_seen","old_nll","new_nll"))+"|")
    notes+=["","逐次比较主方案写回前、写回后与等代价单系数。在同一开发流内重复测量，不视作额外训练。",""]
    return z


def evaluate(root):
    folder=root/"results"
    cfg=get(root/"lock.json")
    assert cfg==get(folder/"lock.json")
    expected={f"{s}-{seed}-{arm}.json" for s in ("vision","language") for _,seed in cfg["pairs"]
              for arm in names(cfg,s)}
    assert expected=={x.name for x in folder.glob("*-??????-*.json")}
    assert all(len(get(folder/n)["stages"])==10 for n in expected)
    notes=["# 按当前训练余量约束真实模型写回","",
           "各列取十任务流的均值，AP 后为样本标准差。原始训练头或完整词表是主指标。"
           "AF 与差值用百分点，分类精度用百分数。状态为原始输出所需的额外跨任务数值状态，"
           "不含单独的统计分类器。时间含训练、写回、图像统计读出，扣除评价与额外诊断。状态不含训练时的工作区和公共类别编号。",""]
    decision={}
    for setting in ("vision","language"):
        language=setting=="language"
        runs,checks,probes,scores=collect(folder,cfg,setting)
        direct=[a for a in names(cfg,setting) if a in cfg["arms"] and a!="base"]
        stats={a:statistics_for(checks,a) for a in direct}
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
            if arm!="guard":
                paired[arm+"/"+h]=contrast(scores,"guard",arm,h)
        notes+=["","guard 减去同读出的其他方案，列逐项配对 t 95% 区间。","",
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
        counter=summarize(notes,stats,probes)
        core=stats["guard"]
        valid=(core["telescoping"]<1.e-8 and core["secant"]<1.e-7 and core["infeasible"]<=1.e-7
               and core["dual_gap"]<=1.e-6 and core["worst"]>=0 and core["missed"]==0 and
               min(core["separation"],core["increase"],core["movement_gap"])>=-1.e-5
               and core["relative_energy"]<.99 and core["planes"]>0)
        evidence=(core["separated"]>0 and counter["scalar_failures"]>0
                  and counter["accepted_old_seen"]>counter["proposal_old_seen"]
                  and counter["accepted_new_seen"]>=counter["proposal_new_seen"]-1.)
        base={k:v[0] for k,v in paired["base/raw"].items()}
        adequate=(base["acc"]>=1 and base["aaa"]>0 and base["old"]>=1 and base["af"]<=-.5
                  and min(base["last"],base["plasticity"])>=-1)
        positive={arm:all(paired[arm+"/raw"][k][0]>0 for k in ("acc","aaa"))
                  for arm in names(cfg,setting) if arm not in ("guard","base")}
        controls=[arm for arm in direct if arm!=cfg["primary"]]
        passing=valid and adequate and evidence and all(positive[a] for a in controls)
        if cfg["confirm"]:
            passing=passing and paired["base/raw"]["acc"][1]>0.
        decision[setting]=dict(numerical=valid,base=adequate,controls=positive,qualifies=passing,
                               evidence=evidence,stats=stats,counterfactual=counter,base_difference=base)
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
