"""Evaluate the pre-declared hierarchy. Inputs are complete paired test summaries."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT/"results"
sys.path.insert(0,str(ROOT.parent/"response_optimizer"))
from statistics_tools import collect,delta,interval,signs


def holm(probabilities):
    adjusted = {}
    last = 0.
    for i,name in enumerate(sorted(probabilities,key=probabilities.get)):
        last = max(last,(len(probabilities)-i)*probabilities[name])
        adjusted[name] = min(1.,last)
    return adjusted


def tests(group,m):
    h = "/"+group["head"]
    main = group["primary"]+h
    raw = group["primary"]+"/raw"
    endpoints = [("同读出 FOGO",main,"fogo"+h,"acc",1),
                 ("原始头 FOGO",raw,"fogo/raw","acc",1),
                 ("同读出全过程",main,"fogo"+h,"aaa",1),
                 ("同读出遗忘降低",main,"fogo"+h,"af",-1),
                 ("相同读出冻结特征",main,"frozen"+h,"acc",1),
                 ("分层固定比例",main,"vector"+h,"acc",1),
                 ("分层预置日程",main,"profile"+h,"acc",1)]
    if h!="/unit":
        endpoints += [("同一更新加运输",main,group["primary"]+"/unit","acc",1),
                      ("常规联合读出",group["primary"]+"/unit","fogo/unit","acc",1)]
    if group["primary"]!="block":
        endpoints.append(("基础三段分配",main,"block"+h,"acc",1))
    if "offline" in group["arms"]:
        endpoints.append(("两种时间尺度都固定",main,"offline"+h,"acc",1))
    if "lifted" in group["arms"]:
        endpoints.append(("FOGO 加三段修正","lifted"+h,"fogo"+h,"acc",1))
    results = {}
    for name,a,b,key,sign in endpoints:
        diff = [sign*v for v in delta(m,a,b,key)]
        results[name] = dict(left=a,right=b,metric=key,direction=sign,estimate=interval(diff),
                             p=signs(diff),wins=sum(v>1.e-10 for v in diff),pairs=len(diff))
    primary = [k[0] for k in endpoints[:2]]
    adj = holm({key:r["p"] for key,r in results.items() if key not in primary})
    for key,row in results.items():
        row["p_report"] = max(results[k]["p"] for k in primary) if key in primary else adj[key]
        row["supports"] = row["estimate"][1]>0 and row["p_report"]<=.05
    gate = all(results[k]["supports"] and results[k]["estimate"][0]>=2. for k in primary)
    return results,gate


def describe(group,name):
    m,c = collect(DATA,group["pairs"],group["arms"],official=True,transports=group["transports"])
    stats,gate = tests(group,m)
    result = dict(outcomes=stats,primary=gate)
    lines = ["# "+group["title"]+"的预定比较","",
             "单位为百分点。前两行共同检验同一读出和各自原始头两个 ACC 要求，报告两个 p 值中的较大者。"
             "其余各行构成该组的次要检验族。"
             "区间为按训练流配对的逐项双侧 t 95% 区间。p 值为对称零假设下枚举正负号的双侧结果，"
             "次要族最右两列采用 Holm 校正。固定类序的结果只检查重复性。","",
             "|比较|左侧|右侧|量|改善与区间|正向/总数|原 p|报告 p|正向支持|",
             "|---|---|---|---|---:|---:|---:|---:|---|"]
    for key,r in stats.items():
        a,lo,hi = r["estimate"]
        lines.append(f"|{key}|{r['left']}|{r['right']}|{r['metric']}|{a:+.2f} [{lo:+.2f}, {hi:+.2f}]|"
                     f"{r['wins']}/{r['pairs']}|{r['p']:.5f}|{r['p_report']:.5f}|"
                     f"{'支持' if r['supports'] else '不足'}|")
    lines.extend(["","AF 按右减左表示改善，其余按左减右。正向支持同时要求区间下限大于零、报告 p 不超过 0.05。"
                  "两行主要目标还要求均差各至少 2 pp。不同随机流共享训练图片和测试图片，"
                  "推断条件限于同一份 CIFAR-100。","",
                  "## 当前组学习能力","",
                  "下面的差值均为候选减参照，分别报告平均差和 95% 区间。当前组均值采用每个任务刚学完的准确率，"
                  "第十组单列。门槛按均值比较，不能解释为统计非劣。","",
                  "|候选|对照|当前组均值差|第十组差|", "|---|---|---:|---:|"])
    for h in dict.fromkeys([group["head"],"unit","raw"]):
        main = group["primary"]+"/"+h
        result[h] = {}
        for b in ("adam/raw","fogo/raw","fogo/"+group["head"],"frozen/"+group["head"]):
            details = {}
            cells = []
            for key in ("plasticity","last"):
                vals = interval(delta(m,main,b,key))
                details[key] = vals
                cells.append(f"{vals[0]:+.2f} [{vals[1]:+.2f}, {vals[2]:+.2f}]")
            result[h][b] = details
            lines.append(f"|{main}|{b}|"+"|".join(cells)+"|")
    main = group["primary"]+"/"+group["head"]
    protection = {b:all(interval(delta(m,main,b,k))[0]>=-1 for k in ("plasticity","last"))
                  for b in ("adam/raw","fogo/raw")}
    result["new_class_checks"] = protection
    (DATA/name/"decisions.md").write_text("\n".join(lines)+"\n")
    (DATA/name/"decisions.json").write_text(json.dumps(result,indent=2)+"\n")
    print(name,"primary",gate,"plasticity",protection)


if __name__=="__main__":
    for name,group in json.loads((ROOT/"lock.json").read_text())["cohorts"].items():
        describe(group,name)
