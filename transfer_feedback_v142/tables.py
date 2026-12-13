"""Matched estimates. Only independent training streams enter cross-stream means."""
from pathlib import Path
from statistics import mean,median
import csv

out=Path("results")
def read(name):
    with (out/(name+".csv")).open() as f:
        return list(csv.DictReader(f))

def estimate(rows,cols,op=mean,places=3):
    return "|".join(f"{op(float(r[k]) for r in rows):.{places}f}" for k in cols.split())

def table(title,headers,lines):
    parts.extend(["## "+title,"","|"+headers+"|","|"+"---|"*(headers.count("|")+1)])
    parts.extend("|"+s+"|" for s in lines)
    parts.append("")

def byk(rows):
    for name,k in zip(("全部","ResNet","DeiT","Qwen"),(None,"cnn","transformer","language")):
        yield name,[r for r in rows if k is None or r["kind"]==k]

parts=["# v142　按模型和时距的分解","","同一流的所有分支共用相同任务和批次。全部代表九条流，各模型三条。参数比和余弦取中位数，误差和准确率等权平均。",""]
arms=read("outcomes")
eff=read("effects")
pred=read("prediction")
checks=read("checks")
table("共享未来梯度与重算梯度的差异","模型|停转后|反馈 / 直接|直接 / 漂移|反馈 / 漂移|反馈与直接余弦|起始与实际余弦|共同梯度预测余弦|反馈投影",
      [name+"|"+lag+"|"+estimate([r for r in rows if r["lag"]==lag],
        "feedback_ratio direct_rel feedback_rel hf_cos history_cos replay_cos proj_F",median)
       for name,rows in byk(eff) for lag in ("1","5","15","30","end")])
table("五步预测的相对向量误差","模型|方法|全部窗|首窗|后续窗|尾窗|平均余弦",
      [name+"|"+method+"|"+estimate([r for r in rows if r["model"]==method],"error first later last cosine",mean,4)
       for name,rows in byk(pred) for method in ("carry","D","DM","DMV","DCMV")])
table("开发集终点分数和相对普通训练的变化，单位为 % 和百分点",
      "模型|分支|旧|新|Δ旧|Δ新|Δ旧任务内|Δ新任务内|Δ旧交叉熵|Δ新交叉熵",
      [name+"|"+arm+"|"+estimate([r for r in rows if r["lag"]=="end" and r["arm"]==arm],
        "old new delta_old delta_new delta_within delta_new_within delta_old_ce delta_new_ce")
       for name,rows in byk(arms) for arm in ("base","live","frozen","direct","moments_only","random")])
table("前缀比较，累计修正和距离均为欧氏范数","模型|旋转比例|随机比例|累计修正|随机累计修正|起点距离|随机起点距离|终点距离|随机终点距离|只换两矩终点距离",
      [name+"|"+estimate(rows,"rotated_share random_share c random_c start random_start end random_end moments_end",median,5)
       for name,rows in byk(checks)])
(out/"tables.md").write_text("\n".join(parts))
