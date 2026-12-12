"""Explanatory analysis only. The locked endpoints and tests live in v56."""
from pathlib import Path
from statistics import mean,stdev,median
import csv
import json
import sys
import math

ROOT=Path(__file__).resolve().parent
FORMAL=ROOT.parent/"cifar100_official_v56"
sys.path.insert(0,str(ROOT.parent/"response_optimizer"))
from statistics_tools import recalculate,interval

NAMES={"adam":"Adam","dual":"OptCL","muon":"Muon","fogo":"FOGO","frozen":"冻结表征"}
LADDER=[
    ("逐项加入","retract","adam","每段固定回退"),
    ("逐项加入","vector","retract","转移候选分数"),
    ("逐项加入","profile","vector","逐轮日程代替每段常数"),
    ("逐项加入","block","profile","实时求解代替日程"),
    ("逐项加入","dual","block","临时位移"),
    ("控制","vector","label","候选分数对等尺度标签"),
    ("控制","block","scalar","三段对单一比例"),
    ("控制","block","noold","长期提交中的旧响应"),
    ("控制","dual","hybrid","固定长期系数，临时比例实时"),
    ("控制","dual","static","长期系数实时，固定临时比例"),
    ("控制","dual","offline","两部分均固定"),
    ("控制","dual","profile","长期与临时一起改变"),
    ("控制","lifted","fogo","在 FOGO 提议上加入长期分配"),
]
KEYS=("acc","af","aaa","plasticity","old","last")


def read(path):
    return json.loads(path.read_text())


def export(path,rows):
    with path.open("w",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def stage(rowlist):
    end=[z["seen"] for z in rowlist[-1]]
    t=len(end)
    af=mean(max(row[j]["seen"] for row in rowlist[j:])-s for j,s in enumerate(end[:-1])) if t>1 else 0.
    return dict(ap=mean(end),af=af,current=end[-1],old=mean(end[:-1]) if t>1 else None)


def cost(data,h):
    st=data["stages"]
    common=h=="within"
    # A single common readout (not the sum of all parallel diagnostics).
    def retained(r):
        return r["standby"]+r["retained"]+(r["readout_one"] if common else 0)
    point=max(st[:-1],key=retained)
    return dict(minutes=sum(r["train" if common else "update"] for r in st)/60,
                final_readout_minutes=sum(r["readout"] for r in st)/60 if common else 0.,
                persistent_mib=retained(point)/2**20,
                reference_mib=point["retained"]/2**20,
                standby_mib=point["standby"]/2**20,
                readout_mib=point["readout_one"]/2**20 if common else 0.,
                peak_mib=max(r["peak"] for r in st)/2**20)


def show(x):
    return f"{mean(x):.2f} ± {stdev(x):.2f}"


def execution_group(order,seed):
    # The first three complete pairs ran on one device, all other pairs on the second.
    if 4401<=order<=4412:
        assert seed==331101+(order-4401)
        return 5 if order<=4403 else 0
    assert order==42 and 332101<=seed<=332106
    return 0


def compared_to_adam(ids,summary,h):
    rows=[]
    for arm in ("muon","fogo","dual"):
        assert len(summary[arm])==len(summary["adam"])==len(ids)
        for (order,seed),a,b in zip(ids,summary[arm],summary["adam"]):
            diff={k:a[k]-b[k] for k in KEYS}
            carry=.9*(a["bwt"]-b["bwt"])
            assert math.isclose(diff["acc"],diff["plasticity"]+carry,abs_tol=1.e-8)
            rows.append(dict(order=order,seed=seed,device=execution_group(order,seed),
                             head=h,arm=arm,**diff,after_learning=carry,
                             minutes=a["minutes"],adam_minutes=b["minutes"],
                             ratio=a["minutes"]/b["minutes"],
                             extra_mib=a["persistent_mib"]-b["persistent_mib"]))
    return rows


def explain_cost(rows):
    lines=["### 相同类序、种子和设备下各方法减 Adam","",
           "先在每条流内减 Adam。首次学完差加后续变化贡献恰为 AP 差。"
           "该贡献为旧九组 BWT 差乘 0.9，不能直接用 AF 差替换。"
           "AP 胜出只计严格大于零。耗时倍数是每一对相除后取中位数，"
           "额外状态取各对差的最大值。这里只做描述性分解。","",
           "|设备|优化器|AP 差|首次学完差|后续变化贡献|AP 胜出|用时倍数|额外状态 MiB|",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    groups=sorted({r["device"] for r in rows},reverse=True)
    for gpu in groups+([None] if len(groups)>1 else []):
        for arm in ("muon","fogo","dual"):
            selected=[r for r in rows if r["arm"]==arm and (gpu is None or r["device"]==gpu)]
            gaps=[f"{mean(r[k] for r in selected):+.2f}" for k in ("acc","plasticity","after_learning")]
            times=median(r["ratio"] for r in selected)
            state=max(r["extra_mib"] for r in selected)
            wins=sum(r["acc"]>0 for r in selected)
            label="全部" if gpu is None else f"GPU {gpu}"
            lines.append("|"+"|".join([label,NAMES[arm],*gaps,f"{wins}/{len(selected)}",
                                         f"{times:.2f}",f"{state:+.2f}"])+"|")
    return lines+[""]


def assemble(name,spec):
    ids=spec["pairs"]
    dest=ROOT/name
    dest.mkdir(exist_ok=True)
    data={}
    for arm in spec["arms"]:
        items=[read(FORMAL/"results"/f"{seed}-{arm}.json") for o,seed in ids]
        assert len(items)==len(ids)
        assert [(item["order"],item["seed"]) for item in items]==[tuple(k) for k in ids]
        assert all(item["split"]=="official" and len(item["stages"])==10 for item in items)
        data[arm]=items
    assert "within" in spec["transports"] and spec["primary"]=="dual"
    lines=["# "+spec["title"],"",
           "前两表均来自同一批完整十任务轨迹，AP 为最终百类准确率，AF 为前九组的阶段末峰值至最终值的平均下降。"
           "± 为样本标准差。墙钟为每条训练流分钟数均值，状态和训练峰值取最大值。原始头时间扣除共同统计读出。"
           "完整候选与对照在表中保留原名。",""]
    output,controls,trajectories,reference=[],[],[],[]
    for h,title in (("within","共同统计读出"),("raw","真实分类头")):
        lines += [f"## {title}","","|更新|AP %|AF pp|AAA %|当前 %|旧组 %|末组 %|分钟|状态 MiB|训练峰值 MiB|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        summary={}
        for arm in ("adam","muon","fogo","dual","frozen",*dict.fromkeys(
                x for x in spec["arms"] if x not in NAMES)):
            if arm not in data or (arm=="frozen" and h=="raw"):
                continue
            summary[arm]=[]
            for k,item in enumerate(data[arm]):
                single=recalculate(item["matrices"][h])
                resource=cost(item,h)
                summary[arm].append(dict(**single,**resource))
                output.append(dict(order=item["order"],seed=item["seed"],arm=arm,head=h,**single,**resource))
                if arm in NAMES:
                    matrix=item["matrices"][h]
                    for t in range(1,11):
                        props=stage(matrix[:t])
                        trajectories.append(dict(order=item["order"],seed=item["seed"],arm=arm,head=h,
                                                 stage=t,**props))
                    assert math.isclose(props["ap"],single["acc"],abs_tol=1.e-9)
                    assert math.isclose(props["af"],single["af"],abs_tol=1.e-9)
            vals={k:[item[k] for item in summary[arm]] for k in summary[arm][0]}
            numbers=[show(vals["acc"]),show(vals["af"])]
            numbers += [f"{mean(vals[k]):.2f}" for k in ("aaa","plasticity","old","last","minutes")]
            numbers += [f"{max(vals[k]):.2f}" for k in ("persistent_mib","peak_mib")]
            lines += ["|"+NAMES.get(arm,arm)+"|"+"|".join(numbers)+"|"]
        lines += ["","### 配对差","",
                  "每一行是左项减右项。AP 区间为描述性的逐项双侧配对 t 95% 区间。AF 的负差表示遗忘较少。"
                  "控制行里的固定或删除指右侧分支。正式推断以预先固定的检验为准。","",
                  "|类型|解释|左项|右项|AP 差和区间|AF 差|AAA 差|当前差|旧组差|末组差|",
                  "|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
        compare=[("四方","对 "+NAMES[a],"dual",a) for a in ("adam","muon","fogo")]
        compare += [(kind,explain,left,right) for kind,left,right,explain in LADDER]
        for kind,explain,left,right in compare:
            if {left,right}-summary.keys():
                continue
            delta={k:[a[k]-b[k] for a,b in zip(summary[left],summary[right])] for k in KEYS}
            for i,(order,seed) in enumerate(ids):
                controls.append(dict(head=h,kind=kind,order=order,seed=seed,left=left,right=right,
                                     **{k:v[i] for k,v in delta.items()}))
            a,lo,hi=interval(delta["acc"])
            numbers=[f"{a:+.2f} [{lo:+.2f}, {hi:+.2f}]"]+[f"{mean(delta[k]):+.2f}" for k in KEYS[1:]]
            lines+=["|"+ "|".join((kind,explain,left,right,*numbers))+"|"]
        lines += [""]
        rows=compared_to_adam(ids,summary,h)
        reference.extend(rows)
        lines+=explain_cost(rows)
    lines+=["## 成本口径","",
            "跨任务状态取前九个真实交接点上同时需要的方向记忆、长期权重和读出的最大总量。"
            "共同读出使用训练中实际记录的等尺寸单策略读出存储量，临时部署时会保留两份，"
            "原始头不计这部分。两个头的训练显存列共用一次包含并行读出的峰值。"
            "训练时间包含额外分配与转移，排除评估。共同读出时间含同时生成其他诊断读出的成本。"
            "设备按[迁移记录](../../cifar100_official_v56/execution_zh.md)分组。"
            "不同设备对应的序列和运行时段不同，不能用这些数据比较卡的性能。","",
            "[每条轨迹的状态与时间](cost.csv) · [与 Adam 的逐对分解](versus_adam.csv) · "
            "[逐个配对的组件差](controls.csv) · [阶段曲线数据](stages.csv)"]
    export(dest/"cost.csv",output)
    export(dest/"versus_adam.csv",reference)
    export(dest/"controls.csv",controls)
    export(dest/"stages.csv",trajectories)
    (dest/"tables.md").write_text("\n".join(lines)+"\n")
    print(name,len(output),"paired arm/readout rows",len(controls),"differences",len(trajectories),"stage rows")


if __name__=="__main__":
    manifest=read(FORMAL/"lock.json")
    assert manifest==read(FORMAL/"results/lock.json")
    expected={f"{s}-{a}.json" for spec in manifest["cohorts"].values()
              for _,s in spec["pairs"] for a in spec["arms"]}
    assert len(expected)==210 and expected=={x.name for x in (FORMAL/"results").glob("??????-*.json")}
    for group,spec in manifest["cohorts"].items():
        assemble(group,spec)
