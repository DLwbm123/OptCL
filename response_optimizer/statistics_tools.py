"""Post-training analysis. No torch imports and no model access."""
from pathlib import Path
from itertools import product
from statistics import mean, stdev, median
from math import sqrt, isclose
import json
import csv
from scipy.stats import t

COLUMNS = ("acc", "aaa", "af", "old", "last", "plasticity", "bwt", "within", "cross")


def recalculate(matrix):
    assert [len(row) for row in matrix]==list(range(1,11))
    rows = [[v["seen"] for v in row] for row in matrix]
    for row in matrix:
        assert all(0<=v["seen"]<=v["within"]<=100 and
                   0<=v["cross"]<=100-v["seen"]+1.e-8 for v in row)
    old = rows[-1][:-1]
    diag = [row[-1] for row in rows]
    bwt = mean(old)-mean(diag[:-1])
    forgetting = mean(max(row[i] for row in rows[i:])-a for i,a in enumerate(old))
    assert forgetting>=-bwt-1.e-8
    return dict(zip(COLUMNS, (mean(rows[-1]), mean(map(mean,rows)), forgetting,
                              mean(old), rows[-1][-1], mean(diag), bwt,
                              mean(a["within"] for a in matrix[-1]),
                              mean(a["cross"] for a in matrix[-1]))))


def collect(folder, pairs, arms, official=False, transports=()):
    tracks, budget = {}, {}
    assert len({k[1] for k in pairs})==len(pairs)
    for order, seed in pairs:
        matched = None
        for arm in arms:
            data = json.loads((folder/f"{seed}-{arm}.json").read_text())
            assert (data["order"],data["seed"],data["arm"])==(order,seed,arm)
            assert data["split"]==("official" if official else "development")
            assert len(data["stages"])==10
            assert data["train_per_task"]==(5000 if official else 4500)
            assert data["eval_per_task"]==(1000 if official else 500)
            assert data["steps"]==(0 if arm=="frozen" else (600 if official else 540))
            cls = data["classes"]
            assert sorted(sum(cls,[]))==list(range(100)) and len(cls)==10 and all(len(i)==10 for i in cls)
            if matched is None:
                matched = cls
            assert matched==cls
            stages = data["stages"]
            report = {key:sum(s[key] for s in stages) for key in ("train","update","readout","evaluate")}
            report.update({key:max(s[key] for s in stages)*1.e-6
                           for key in ("peak","state","readout_bytes","retained")})
            if transports:
                report.update({key:max(s[key] for s in stages)*1.e-6
                               for key in ("standby","readout_one","readout_all")})
            budget.setdefault(arm,[]).append(report)
            assert set(data["matrices"])==set(transports)|({"unit"} if arm=="frozen" else {"unit","raw"})
            for head, matrix in data["matrices"].items():
                row = recalculate(matrix)
                for name,value in row.items():
                    assert isclose(value,data["endpoints"][head][name],abs_tol=1.e-8)
                tracks.setdefault(f"{arm}/{head}",[]).append(row)
    return tracks,budget


def delta(tracks, left, right, col):
    return [a[col]-b[col] for a,b in zip(tracks[left],tracks[right])]


def interval(values):
    m = mean(values)
    half = float(t.ppf(.975,len(values)-1))*stdev(values)/sqrt(len(values))
    return m,m-half,m+half


def signs(values):
    observed = abs(sum(values))
    more = sum(abs(sum(s*v for s,v in zip(ss,values)))>=observed-1.e-9
               for ss in product((-1,1), repeat=len(values)))
    return more/(2**len(values))


def write_tables(folder, pairs, tracks, budget, comparisons, tag, stem=""):
    prefix = folder/stem if stem else folder
    prefix.mkdir(exist_ok=True)
    with (prefix/"individual.csv").open("w",newline="") as stream:
        out = csv.writer(stream,lineterminator="\n")
        out.writerow(("order","seed","arm","head",*COLUMNS))
        for name, scores in tracks.items():
            for key, row in zip(pairs,scores):
                out.writerow((*key,*name.split("/"),*(f"{row[c]:.8f}" for c in COLUMNS)))
    rows = [f"# {tag}","",
            "ACC 为最终已见类准确率，AAA 为各阶段末已见类准确率的平均值，AF 为前九组历史最高值相对最终值的平均下降，"
            "BWT 为最终值减对应组学完时的准确率。当前指各组刚学完时的准确率均值。组内列限于已知正确组别的诊断。"
            "所有精度以百分数表示，AF 和 BWT 为百分点。± 为样本标准差。","",
            "|方案与读出|ACC ± SD|AAA|AF|旧九组|末组|当前|BWT|组内|跨组错误|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, scores in tracks.items():
        result = [f"{mean(r[c] for r in scores):.2f}" for c in COLUMNS]
        result[0]+=f" ± {stdev(r['acc'] for r in scores):.2f}"
        rows.append("|"+name+"|"+"|".join(result)+"|")
    rows.extend(["","## 成对差异","",
                 "差值为左减右，单位为百分点。区间为逐项双侧 t 95% 区间。附对称零假设下枚举全部正负号的双侧 p 值，未做多重比较校正。"
                 "探索性比较不能单独作为确认性结论。正向计数只按数值大于零计算，AF 更小更好。","",
                 "|比较|量|均差|95% CI|正向|p|各对差|","|---|---|---:|---|---:|---:|---|"])
    for left,right,cols in comparisons:
        for col in cols:
            d = delta(tracks,left,right,col)
            m,lo,hi = interval(d)
            rows.append(f"|{left} − {right}|{col}|{m:+.2f}|[{lo:+.2f}, {hi:+.2f}]|"
                        f"{sum(x>0 for x in d)}/{len(d)}|{signs(d):.4f}|" +
                        ", ".join(f"{x:+.2f}" for x in d)+"|")
    rows.extend(["","## 计算与状态","",
                 "时间取各次完整训练的中位数。更新包含任务起点、优化器及修正。已为修正算出的出口特征直接用于读出，"
                 "无修正的方法将这一次特征提取消耗记在读出。状态列为记录时去重的数值存储，扣除模型，另列分析读出；"
                 "跨任务列只计优化器带入下一任务的存储。显存为 PyTorch 训练和写入阶段峰值，不含测评，非整卡占用。"
                 "字节数取跨任务和跨序列的最大值，十进制 MB。","",
                 "|方案|更新 s|读出 s|合计 s|评估 s|状态 MB|跨任务 MB|读出 MB|显存 MB|",
                 "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for arm,reps in budget.items():
        cost = [median(r[k] for r in reps) for k in ("update","readout","train","evaluate")]
        cost += [max(r[k] for r in reps) for k in ("state","retained","readout_bytes","peak")]
        rows.append(f"|{arm}|"+"|".join(f"{v:.2f}" for v in cost)+"|")
    if all("standby" in b for reps in budget.values() for b in reps):
        rows.extend(["","### 部署时的额外存储","",
                     "上表的跨任务列只计优化器码本，读出列只计一个已拟合读出。下表另外列出临时模型部署时为下次训练保存的长期参数、"
                     "单一读出策略需要同时保留的读出总量，以及所有并行统计的读出总量。单一策略和并行统计是两种运行口径，不能相加。"
                     "上述状态按数值存储计算，未计 Python 容器和工作区开销。","",
                     "|方案|长期参数备份 MB|单一策略读出 MB|并行读出合计 MB|","|---|---:|---:|---:|"])
        for arm,reps in budget.items():
            amounts = [max(r[k] for r in reps) for k in ("standby","readout_one","readout_all")]
            rows.append(f"|{arm}|"+"|".join(f"{v:.2f}" for v in amounts)+"|")
    (prefix/"tables.md").write_text("\n".join(rows)+"\n")
    print("\n".join(rows[6:6+len(tracks)]))
