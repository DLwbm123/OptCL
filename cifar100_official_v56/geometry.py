"""Training-only, same-proposal diagnostics for a locked official batch."""
from pathlib import Path
import sys
import json
from collections import defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from response_optimizer.qp import box_minimum

DATA = ROOT/"results"
read = lambda p:json.loads(p.read_text())
PROFILE = read(ROOT.parent/"cifar100_schedule_v52/schedule.json")
FIXED = np.array([0.08730294862339552,0.3044898514940063,0.32184393525462435])


def summarize(row,t,e):
    geo = row["geometry"]
    k,g,target = (np.asarray(geo[key]) for key in ("k","g","target"))
    a = np.asarray(row["a"])
    scale = float(k.sum())
    assert scale>1.e-14
    k,g,target = k/scale,g/scale,target/scale
    d = a@target@a
    old = a@(g-target)@a
    r = geo["radius_sq"]/scale
    ratio = ((np.sqrt(max(0.,d))-np.sqrt(r)/2)**2+old)/(r/4)
    assert ratio<=1.+1.e-6 and old>=-1.e-8
    q = k.sum(1)
    f = lambda b:1.+b@(g@b-2*q)
    pred = f(a)
    assert abs(pred-row["loss"]/scale)<1.e-7
    def compare(x):
        z = x-a
        excess = f(x)-pred
        assert excess>=z@g@z-1.e-7
        return excess
    fixed = compare(FIXED)
    profile = compare(np.array(PROFILE[int(t>0)][e]))
    scalar = compare(np.full(3,row["scalar"]))
    assert abs(scalar-(row["base"]-row["loss"])/scale)<1.e-7
    return dict(k=k,g=g,a=a,pred=pred,ratio=ratio,scalar=scalar,fixed=fixed,profile=profile,
                stage=t,epoch=e)


def pooled(items,by_position):
    groups = defaultdict(list)
    for v in items:
        key = (v["stage"] if by_position else int(v["stage"]>0),v["epoch"])
        groups[key].append(v)
    gap,disp = 0.,0.
    assert len(groups)==(150 if by_position else 30)
    for rows in groups.values():
        k = sum(v["k"] for v in rows)
        g = sum(v["g"] for v in rows)
        _,info = box_minimum(k,g)
        regret = info["loss"]-sum(v["pred"] for v in rows)
        b = sum(v["g"]@v["a"] for v in rows)
        center = np.linalg.lstsq(g,b,rcond=1.e-12)[0]
        var = sum((v["a"]-center)@v["g"]@(v["a"]-center) for v in rows)
        assert regret>=var-1.e-6*len(rows) and var>=-1.e-6
        gap += regret
        disp += var
    return dict(regret=gap/len(items),dispersion=disp/len(items))


def process(items):
    row = {key:float(np.mean([v[key] for v in items])) for key in ("pred","scalar","fixed","profile")}
    row["count"] = len(items)
    row["max_disk"] = max(float(v["ratio"]) for v in items)
    row["shared"] = pooled(items,False)
    row["position"] = pooled(items,True)
    assert row["shared"]["regret"]<=min(row["profile"],row["fixed"])+1.e-6
    assert row["position"]["regret"]<=row["shared"]["regret"]+1.e-6
    return row


def analyze(name,group):
    lines = ["# 同一批提议上的响应代价","",
             "按每次全部退回骨干时的代价归一化。除次数及圆盘比外，均为归一化代价的百分数。"
             "越小越好。后三个日程均只看轮次等位置，不看本次提议。"
             "30 和 150 时点的日程在分析时才计算，未实际写入模型。","",
             "|轨迹|次数|最大圆盘比|最优代价|单比例多付|固定向量多付|预置日程多付|30 时点最优多付|30 时点下界|150 时点最优多付|150 时点下界|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    summary = {}
    for arm in group["arms"]:
        if arm not in ("dual","block","lifted","frontier","prior"):
            continue
        items = []
        for order,seed in group["pairs"]:
            d = read(DATA/f"{seed}-{arm}.json")
            assert d["order"]==order and d["split"]=="official"
            rows = [summarize(r,t,e) for t,s in enumerate(d["stages"]) for e,r in enumerate(s["checks"])]
            assert len(rows)==150
            items.extend(rows)
        stats = process(items)
        cells = [stats[k] for k in ("pred","scalar","fixed","profile")]
        cells.extend(stats[g][k] for g in ("shared","position") for k in ("regret","dispersion"))
        lines.append(f"|{arm}|{len(items)}|{stats['max_disk']:.5f}|"+"|".join(f"{100*x:.4f}" for x in cells)+"|")
        summary[arm] = stats
    lines += ["","分解只适用于各自实际经过的候选更新。重复的长期路径不增加独立样本数。"
              "即使最好的离线日程也要多付代理代价，不代表实际分类准确率一定更低。"]
    (DATA/name/"geometry.md").write_text("\n".join(lines)+"\n")
    (DATA/name/"geometry.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(name,"verified",list(summary))


if __name__=="__main__":
    for name,group in read(ROOT/"lock.json")["cohorts"].items():
        analyze(name,group)
