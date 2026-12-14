"""Read the full-precision paired summaries. Use common round-half-up formatting."""
import json
from pathlib import Path
from decimal import Decimal,ROUND_HALF_UP
import csv

out=Path.cwd()/"results"


def table(name):
    with (out/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def fmt(x,sign=False):
    if x in ("",None):
        return "—"
    v=Decimal(str(round(float(x),9))).quantize(Decimal("0.01"),rounding=ROUND_HALF_UP)
    return (f"{v:+.2f}" if sign else f"{v:.2f}").replace("-","−")


def main():
    cfg=json.loads(Path("lock.json").read_text())
    name=cfg["version"]
    chosen=cfg["gate"]["primary"]
    names=dict(base="普通训练",joint_net="v159d",integer_repair="v158c",fogo="FOGO",plain="v160e",
        two="原方向至多两步",pool="六项目标共同下降",absolute="F 绝对损失",same="重复使用 A",
        only_in="F 仅组内",only_out="F 仅对外",reserve="保留旧方向收益")
    names.update(cfg.get("labels",{}))
    names[chosen]=f"**{name} 主方案**"
    summary={(r["group"],r["arm"]):r for r in table("summary")}
    effects={(r["group"],r["reference"],r["metric"]):r for r in table("effects") if r["arm"]==chosen}
    def estimate(row,key):
        return fmt(row[key])+" ± "+fmt(row[key+"_sd"])
    def interval(g,r,k):
        row=effects[g,r,k]
        return fmt(row["delta"],True)+" ["+fmt(row["lo"],True)+", "+fmt(row["hi"],True)+"]"
    lines=[f"# {name}　两任务开发实验完整表","",
        "[结果解读](../report_zh.md) · [统计定义](../reproduce_zh.md) · [各组均值](summary.csv) · [配对区间](effects.csv) · [逐条记录](streams.csv)","",
        f"准确率以百分数表示。各项为 {len(cfg['pairs'])} 组类序与种子的均值 ± 样本标准差，视觉先对同一类序的两个模型等权。遗忘是任务一初分减最终旧分。旧组外错为全部旧样本中，组内能答对却被组外输出超过的百分比。新组外错同理。语言的组外还包括其他词表输出。普通训练在图像为 Adam，语言为 AdamW。","",
        "配对差为主方案减参照，单位为百分点。方括号是按类序成对重抽 20,000 次的 95% 百分位区间，胜负使用未舍入数据。遗忘差为负表示遗忘更少。",""]
    keys=["initial","old","new","avg","forget","old_blocked","new_blocked"]
    n=len(cfg["pairs"])
    for g,caption in [("vision","视觉等权"),("cnn","ResNet-18"),("transformer","DeiT-Tiny"),("language","Qwen LoRA")]:
        lines+=["## "+caption,"","|方案|初分|最终旧分 ↑|最终新分 ↑|均分 ↑|遗忘 ↓|旧组外错 ↓|新组外错 ↓|",
                "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for arm in dict.fromkeys(["base","fogo","integer_repair","joint_net","plain",*cfg["gate"]["controls"],chosen]):
            if (g,arm) in summary:
                lines.append("|"+"|".join([names[arm]]+[estimate(summary[g,arm],k) for k in keys])+"|")
        lines+=["","|参照|旧分差|新分差|均分差|遗忘差|新旧同时提高|",
                "|---|---:|---:|---:|---:|---:|"]
        refs=["base","plain","fogo","joint_net"]+(cfg["gate"]["controls"] if g=="vision" else [])
        for ref in dict.fromkeys(refs):
            if (g,ref,"avg") not in effects:
                continue
            both=effects[g,ref,"avg"]["both_above"]
            lines.append("|"+"|".join([names[ref]]+[interval(g,ref,k) for k in keys[1:5]]+[f"{both}/{n}"])+"|")
        lines.append("")
    lines+=["## 对 Adam 的变化，视觉等权","",
        "旧分保留比例为各方案对 Adam 的旧分增量除以 v160e 对 Adam 的旧分增量。新分追回比例为各方案对 v160e 的新分增量除以 Adam 相对 v160e 的新分优势。先算均值再相除，不截断。分母不为正时留空。","",
        "|方案|少遗忘|新分代价|均分差|旧分保留比例|新分追回比例|","|---|---:|---:|---:|---:|---:|"]
    for r in table("recovery"):
        if r["group"]=="vision":
            parts=[names[r["arm"]]]+[fmt(r[k],True) for k in ("less_forget","new_cost","avg_gain")]
            parts+=[fmt(100*float(r[k]))+"%" if r[k] else "—" for k in ("retained","recovered")]
            lines.append("|"+"|".join(parts)+"|")
    for ref,cap in [("base","Adam"),("plain","v160e"),("fogo","FOGO")]:
        rows=[r for r in table("paired") if r["group"]=="vision" and r["arm"]==chosen and r["reference"]==ref]
        if not rows:
            continue
        assert len(rows)==n
        lines+=["",f"## 主方案相对 {cap} 的逐类序视觉变化","",
                "|类序|种子|初分差|旧分差|新分差|均分差|遗忘差|旧组外错差|新组外错差|",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        lines+=["|"+"|".join([r["order"],r["seed"]]+[fmt(r[k],True) for k in keys])+"|" for r in rows]
    lines+=["","图像模型与语言模型分别采用既定训练协议，额外的选向、验收与重复求导成本不同。本表不作等算力或正式测试集主张。"]
    (out/"tables.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
