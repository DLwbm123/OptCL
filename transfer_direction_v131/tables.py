"""Create compact readers' tables from the verified scores, retaining both repeats."""
from statistics import mean
import json
import csv
from analyze import settings,arms,out

names=dict(cnn="ResNet-18",transformer="DeiT-Tiny",language="Qwen LoRA",
           segmentation="U-Net",policy="两步策略")
labels=["基础","仅回撤","无旧约束","能量约束","平方损失变化","仅末端","不选步长","有符号投影",
        "v130 联合","v130 对应回撤"]


def markdown():
    data=list(csv.DictReader((out/"scores.csv").open()))
    report=json.loads((out/"decision.json").read_text())
    def m(s,a,k):
        items=[float(r[k]) for r in data if r["setting"]==s and r["arm"]==a]
        assert len(items)==2
        return mean(items)
    lines=["# 两任务校正的完整比较","",
           "[协议](../protocol.md) · [全部分数](scores.csv) · [预测方向](probes.csv) · [未舍入判定](decision.json)","",
           "各模型两条配对等权。图像与意图为准确率，分割为逐图 Dice，策略为期望回报，均乘 100。差值在舍入前计算。"
           "旧任务遗忘用其首次得分减去结束得分，越低越好。各列只在相同模型内作比较。分割数据见 "
           "[Jha 等，Kvasir-SEG: A Segmented Polyp Dataset](https://doi.org/10.1007/978-3-030-37734-2_37)。","",
           "## T2 后的旧新均分","",
           "|方案|"+"|".join(names.values())+"|","|---|"+"---:|"*len(settings)]
    for a,label in zip(arms,labels):
        lines.append("|"+label+"|"+"|".join(f"{m(s,a,'average'):.2f}" for s in settings)+"|")
    for key,heading in (("old","旧分"),("loss","旧样本损失"),("restricted","旧类别内的损失")):
        lines+=["","## 预测"+heading+"优劣的正确次数","",
                "|模型|可区分|有符号|能量|平方损失变化|","|---|---:|---:|---:|---:|"]
        block=report["predictive"][key]
        for k in [*settings,"all"]:
            r=block["all"] if k=="all" else block["by_model"][k]
            lines.append("|"+names.get(k,"合计")+"|"+"|".join(str(r[i]) for i in ("n","signed","energy","unsigned"))+"|")
        if key=="restricted":
            lines+=["","只有两种图像分类模型改变了竞争类别范围，其余三项沿用上一张表的损失。"]
    for s in settings:
        d=report["results"][s]
        lines+=["","## "+names[s],"",f"旧任务首次得分 {m(s,'base','initial'):.2f}。"
                +"未通过的条件为 "+("、".join(k for k,v in d["checks"].items() if not v) or "无")+"。","",
                "|方案|旧分|新分|遗忘|均分|主方法减本行均分|配对一差|配对二差|",
                "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for a,label in zip(arms,labels):
            u=d["delta"][a]
            lines.append("|"+label+"|"+"|".join(f"{m(s,a,i):.2f}" for i in ("old","new","forgetting","average"))
                         +"|"+"|".join(f"{v:+.2f}" for v in [u["average"],*u["per_pair"]])+"|")
    (out/"tables.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    markdown()
