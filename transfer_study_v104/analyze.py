"""Recalculate both deployment settings. These are not official test results."""
from pathlib import Path
import sys
import json
import csv
from statistics import mean,stdev
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"response_optimizer"))
from statistics_tools import recalculate,COLUMNS,interval


def get(path):
    return json.loads(path.read_text())


def write(path,d):
    path.write_text(json.dumps(d,ensure_ascii=False,allow_nan=False,indent=2)+"\n")


def table(path,data):
    with path.open("w",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(data)


def contrast(scores,l,r,h):
    return {k:interval([x[k]-y[k] for x,y in zip(scores[l,h],scores[r,h])])
            for k in COLUMNS}


def probes(audit,final,epoch):
    a,b=audit["proposal"],audit["accepted"]
    assert len(a)==len(b)==len(final)
    assert all(v["seen"]==w["seen"] for v,w in zip(b,final))
    if not epoch["fraction"]:
        assert a==b
    pair=dict(accepted=bool(epoch["fraction"]),bound_drop=epoch["before"]-epoch["after"])
    for k in ("seen","nll","local_nll","cross","restricted"):
        if k not in a[0]:
            continue
        delta=[w[k]-v[k] for v,w in zip(a,b)]
        pair["old_"+k]=mean(delta[:-1])
        pair["new_"+k]=delta[-1]
    return pair


def collect(folder,setting,cfg):
    args=cfg[setting]
    anchors=cfg["anchors"] if setting=="vision" else []
    arms=cfg["arms"]+anchors
    scores={}
    individual,matched,logs,encoding=[],[],[],[]
    n=100 if setting=="vision" else 150
    for order,seed in cfg["pairs"]:
        classes=np.random.default_rng(order).permutation(n).reshape(10,-1)
        first=None
        for arm in arms:
            item=get(folder/f"{setting}-{seed}-{arm}.json")
            assert (item["order"],item["seed"],item["arm"],item["split"])==(order,seed,arm,"development")
            assert len(item["stages"])==10 and item["classes"]==classes.tolist()
            assert item["train_per_task"]==args["train"] and item["eval_per_task"]==args["dev"]
            assert item["steps"]==args["steps"]
            heads=("raw","within","unit") if setting=="vision" else ("raw",)
            assert set(item["matrices"])==set(item["endpoints"])==set(heads)
            if arm not in anchors:
                assert item["setting"]==setting and item["trainable"]==args["trainable"]
                diag=item["matrices"]["raw"][0][0]
                if first is None:
                    first=diag
                for k in ("seen","within","cross"):
                    assert abs(first[k]-diag[k])<1.e-8
            for i,stage in enumerate(item["stages"]):
                assert 0<stage["train"]<85700 and stage["peak"]>0
                if arm in anchors:
                    assert len(stage["checks"])==15
                    continue
                if arm=="base":
                    assert not stage["checks"] and not stage["retained"]
                    continue
                assert len(stage["checks"])==args["epochs"]
                assert all(c["history"]==i for c in stage["checks"])
                kept=min(i+1,9)
                expected=kept*(260*((args["trainable"]+255)//256)+24)+8*kept**2
                assert stage["retained"]==expected
                if i<9:
                    assert stage["remember"]["stored"]
                if arm=="radial":
                    assert max(z.get("matched_error",0.) for z in stage["checks"])<1.e-3
                if arm=="robust":
                    if i<9:
                        encoding.append(stage["remember"]["relative_error"])
                    if i:
                        logs.extend(stage["checks"])
                        match=probes(stage["audit"],item["matrices"]["raw"][i],stage["checks"][-1])
                        matched.append(dict(order=order,seed=seed,stage=i+1,**match))
            d=item["stages"]
            for head,matrix in item["matrices"].items():
                row=recalculate(matrix)
                assert all(abs(value-item["endpoints"][head][k])<1.e-8 for k,value in row.items())
                if setting=="language":
                    for step in matrix:
                        for rec in step:
                            assert rec["nll"]>=0 and rec["seen"]<=rec["restricted"]+1.e-8
                            assert rec["restricted"]<=rec["within"]+1.e-8
                            assert rec["outside"]+rec["future"]<=rec["cross"]+1.e-8
                    for k in ("nll","restricted","outside","future"):
                        row[k]=mean(v[k] for v in matrix[-1])
                scores.setdefault((arm,head),[]).append(row)
                individual.append(dict(order=order,seed=seed,arm=arm,head=head,**row,
                    seconds=sum(v["train"] for v in d),calibration=sum(v.get("control",0.) for v in d),
                    memory_mib=max(v["retained"]+v.get("standby",0) for v in d[:-1])/2**20,
                    peak_mib=max(v["peak"] for v in d)/2**20))
    assert len(matched)==9*len(cfg["pairs"]) and len(logs)==len(matched)*args["epochs"]
    return scores,individual,matched,logs,encoding


def certify(logs,encoding):
    stats=dict(windows=len(logs),active=sum(x["relative_norm"]>0 for x in logs),
               rejections=sum(x["attempts"]==2 and not x["fraction"] for x in logs),
               half=sum(x["fraction"]==.5 for x in logs),
               gap=max(x["gap"] for x in logs),radius=max(x["relative_norm"] for x in logs),
               gradient=max(abs(x["current_linear"]) for x in logs),
               violation=max(x["bound_violation"] for x in logs),
               max_increase=max(x["after"]-x["before"] for x in logs),
               mean_relative_norm=mean(x["relative_norm"] for x in logs),
               mean_error=mean(encoding),mean_loss_change=mean(x["loss_change"] for x in logs))
    return stats,(stats["active"]>0 and stats["gap"]<=2.e-6 and stats["radius"]<=.5001 and
                  stats["gradient"]<=.001 and stats["violation"]<=.001 and stats["max_increase"]<=0.)


def evaluate(root):
    folder=root/"results"
    cfg=get(root/"lock.json")
    assert cfg==get(folder/"lock.json")
    expected={f"{s}-{seed}-{arm}.json" for s in ("vision","language")
              for _,seed in cfg["pairs"] for arm in cfg["arms"]+(cfg["anchors"] if s=="vision" else [])}
    assert expected=={x.name for x in folder.glob("*-??????-*.json")}
    assert all(len(get(folder/f)["stages"])==10 for f in expected)
    lines=["# 同一更新器的两个使用场景","",
           "原始输出为主。AP、AAA、首次学完时的当前均值、旧组和末组用百分数，AF 和均差用百分点。"
           "均值与样本标准差按完整十任务流计算。两个场景分别统计。"
           "时间为每条十任务流训练秒数均值，含图像两个共同读出的构建，排除评估和同提议盲测。"
           "状态是原始输出下跨任务额外数值状态的峰值。显存峰值包括数据、模型和计算工作区。",""]
    decision={}
    for setting in ("vision","language"):
        scores,individual,matched,logs,encoding=collect(folder,setting,cfg)
        stats,valid=certify(logs,encoding)
        label="ResNet-18 与 CIFAR-100" if setting=="vision" else "Qwen2.5-1.5B 与 CLINC150"
        lines.extend(["## "+label,"","|更新|读出|AP ± SD|AF|AAA|当前|旧组|末组|训练 s|状态 MiB|峰值 MiB|",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        paired={}
        for (arm,h),rows in sorted(scores.items(),key=lambda x:(x[0][1]!="raw",x[0][1])):
            items=[r for r in individual if r["arm"]==arm and r["head"]==h]
            values=[f"{mean(v['acc'] for v in rows):.2f} ± {stdev(v['acc'] for v in rows):.2f}"]
            values.extend(f"{mean(v[k] for v in rows):.2f}" for k in ("af","aaa","plasticity","old","last"))
            values += [f"{mean(v['seconds'] for v in items):.2f}",
                       f"{max(v['memory_mib'] for v in items):.2f}",f"{max(v['peak_mib'] for v in items):.1f}"]
            lines.append("|"+arm+"|"+h+"|"+"|".join(values)+"|")
            if arm!="robust":
                paired[arm+"/"+h]=contrast(scores,"robust",arm,h)
        lines+=["","各列为主方案减去对应方法的相同读出。区间为逐项配对 t 95% 区间，三个类序的筛查不做确证解释。","",
                "|对照|AP 差 [95% CI]|AAA 差|AF 差|当前差|旧组差|末组差|","|---|---:|---:|---:|---:|---:|---:|"]
        for name,d in paired.items():
            a,lo,hi=d["acc"]
            lines.append(f"|{name}|{a:+.2f} [{lo:+.2f}, {hi:+.2f}]|"+
                         "|".join(f"{d[k][0]:+.2f}" for k in ("aaa","af","plasticity","old","last"))+"|")
        lines+=[""]
        if setting=="language":
            lines+=["|更新|已见代码内 AP|非代码输出 %|末轮平均 NLL|","|---|---:|---:|---:|"]
            for (arm,h),records in scores.items():
                lines.append("|"+arm+"|"+"|".join(f"{mean(r[k] for r in records):.3f}"
                                                for k in ("restricted","outside","nll"))+"|")
            lines+=[""]
        base={k:v[0] for k,v in paired["base/raw"].items()}
        adequate=(base["acc"]>=1 and base["aaa"]>0 and base["old"]>=1 and base["af"]<=-.5 and
                  min(base["last"],base["plasticity"])>=-1)
        positive={arm:all(paired[arm+"/raw"][k][0]>0 for k in ("acc","aaa"))
                  for arm in cfg["arms"] if arm not in ("robust","base")}
        avg={k:mean(v[k] for v in matched) for k in matched[0] if k not in ("seed","order","stage")}
        passing=valid and adequate and positive["recent"] and positive["radial"]
        if cfg["confirm"]:
            passing=passing and paired["base/raw"]["acc"][1]>0.
        decision[setting]=dict(numerical=valid,base=adequate,controls=positive,qualifies=passing,
                               immediate=avg["old_seen"]>0 and avg["old_nll"]<0,
                               stats=stats,counterfactual=avg,base_difference=base)
        write(folder/(setting+"_paired.json"),paired)
        table(folder/(setting+"_individual.csv"),individual)
        table(folder/(setting+"_probes.csv"),matched)
    decision["qualifies"]=all(d["qualifies"] for d in decision.values())
    decision["immediate"]=all(decision[s]["immediate"] for s in ("vision","language"))
    write(folder/"decision.json",decision)
    (folder/"tables.md").write_text("\n".join(lines).strip()+"\n")
    print(json.dumps(decision,indent=2))


if __name__=="__main__":
    evaluate(ROOT)
