"""Development scores by architecture. Separate FOGO's starting point and task-2 loss."""
from pathlib import Path
import csv
import json
from decimal import Decimal,ROUND_HALF_UP

out=Path.cwd()/"results"


def read(name):
    with (out/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def fmt(x,sign=False):
    amount=Decimal(str(round(float(x),9))).quantize(Decimal("0.01"),rounding=ROUND_HALF_UP)
    number=f"{amount:+.2f}" if sign else f"{amount:.2f}"
    return number.replace("-","−")


def main():
    cfg=json.loads(Path("lock.json").read_text())
    assert cfg["gate"]["primary"]=="plain"
    data={(r["group"],r["arm"]):r for r in read("summary")}
    effects={(r["group"],r["reference"],r["metric"]):r for r in read("effects")}
    methods={"base":"普通训练","fogo":"FOGO","integer_repair":"v158c","joint_net":"v159d",
             "bridge":"v160 单步","stable":"v160c 限幅","two":"重算至多两步","fixed":"固定第一步方向",
             "teacher":"去压缩竞争项","plain":"**v160e 重算至多三步**"}
    groups={"vision":"视觉等权","cnn":"ResNet-18","transformer":"DeiT-Tiny","language":"Qwen LoRA"}
    keys=["initial","old","new","avg","forget","old_blocked","new_blocked"]

    def estimate(r,k):
        return fmt(r[k])+" ± "+fmt(r[k+"_sd"])

    def interval(g,ref,k):
        r=effects[g,ref,k]
        return fmt(r["delta"],True)+" ["+fmt(r["lo"],True)+", "+fmt(r["hi"],True)+"]"

    lines=["# v160e　独立开发类序上的全部分支","",
        "[结果解读](../report_zh.md) · [冻结协议](../protocol.md) · [分模型统计](summary.csv) · [主方案的配对差](effects.csv) · [逐条得分](streams.csv)","",
        "每格为 12 组类序和种子上的均值 ± 样本标准差。视觉等权先在同一组内平均 ResNet-18 与 DeiT-Tiny。语言使用完整词表，未纳入 FOGO。图像普通训练为 Adam，语言为 AdamW。所有结果来自两任务开发集。","",
        "初分为任务一结束时的旧分。最终旧分、新分与两者的均分按百分数报告，降幅为初分减最终旧分，以百分点报告。旧组外错表示只在旧类中能答对但完整预测错误的样本占全部旧样本的百分比，新组外错同理。语言中可能被非任务词超过。各行均在统一输出空间评价，组内分解只作事后诊断。",""]
    for g,title in groups.items():
        lines+=["## "+title,"","|方法|初分 ↑|最终旧分 ↑|最终新分 ↑|均分 ↑|降幅 ↓|旧组外错 ↓|新组外错 ↓|",
                "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for arm,name in methods.items():
            if g=="language" and arm=="fogo":
                continue
            r=data[g,arm]
            lines.append("|"+"|".join([name]+[estimate(r,k) for k in keys])+"|")
        lines+=["","每格为 v160e 减参照的配对均值差和 95% 重抽区间。降幅差小于零为遗忘减少。其余三项正值为 v160e 得分更高。","",
                "|参照|最终旧分差|最终新分差|均分差|降幅差|两分同时更高的组数|",
                "|---|---:|---:|---:|---:|---:|"]
        for ref in ("base","fogo","joint_net","bridge","fixed","teacher","two","stable"):
            if (g=="language" and ref=="fogo") or (g!="vision" and ref not in ("base","fogo","joint_net","bridge")):
                continue
            count=effects[g,ref,"avg"]["both_above"]
            lines.append("|"+"|".join([methods[ref]]+[interval(g,ref,k) for k in keys[1:5]]+[count+"/12"])+"|")
        lines.append("")
    lines+=["## 逐个类序看视觉结果","",
            "均为 v160e 减 FOGO。每行先对两个视觉模型等权平均。旧分差等于初分差减降幅差，表内可能有四舍五入偏差。","",
            "|类序|种子|初分差|旧分差|新分差|均分差|降幅差|旧组外错差|新组外错差|",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    by=[r for r in read("by_order") if r["group"]=="vision" and r["arm"]=="plain" and r["reference"]=="fogo"]
    assert len(by)==12
    for r in by:
        lines.append("|"+"|".join([r["order"],r["seed"]]+[fmt(r[k],True) for k in keys])+"|")
    lines+=["","## 对应的 Adam 比较","",
            "均为 v160e 减同流 Adam。共用第一任务终点，降幅差等于最终旧分差的相反数。","",
            "|类序|种子|旧分差|新分差|均分差|降幅差|旧组外错差|新组外错差|",
            "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    by=[r for r in read("by_order") if r["group"]=="vision" and r["arm"]=="plain" and r["reference"]=="base"]
    assert len(by)==12 and all(abs(float(r["initial"]))<1.e-8 for r in by)
    for r in by:
        lines.append("|"+"|".join([r["order"],r["seed"]]+[fmt(r[k],True) for k in keys[1:]])+"|")
    lines+=["","各方法的初始训练、增量训练和额外求解成本不同。v160 系列使用额外的当前任务选向样本，不能用含全部分支和诊断的耗时推断单方法的效率。以完整配置评估，不作等算力主张。"]
    (out/"tables.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
