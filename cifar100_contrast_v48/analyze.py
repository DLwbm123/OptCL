"""Separate proxy behavior from retained model accuracy."""
from pathlib import Path
from statistics import mean
import json

root = Path(__file__).resolve().parent
lines = ["# 梯度干预的几何与实际表现","",
         "每个任务每轮首批各记录一次，共 135 次。正交误差取校正量与原梯度夹角余弦的绝对值。"
         "约束误差除以校正量与约束矩阵的 Frobenius 范数乘积。"
         "实际误差包含低精度梯度的舍入。分离变化为原训练目标所用分离器在本任务训练图的平均分数变化。","",
         "|变体|舍入前相对约束误差最大|实际相对约束误差最大|平均正交误差|附加方向正向次数|平均分离变化|表征损失 pp|重拟合损失 pp|竞争损失 pp|",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for name in ("null","free","random"):
    data = json.loads((root/f"results/316100-{name}.json").read_text())
    checks = [c for s in data["stages"] for c in s["checks"]]
    assert len(checks)==135
    effects = data["shifts"]["unit"]
    loss = [sum(r[k] for r in effects)/45 for k in ("feature","refit","competition")]
    assert abs(sum(loss)+data["endpoints"]["unit"]["bwt"])<1.e-8
    sep = mean(t["separation"][1]-t["separation"][0] for t in data["stages"][1:])
    row = f"|{name}|{max(r['ideal_constraint'] for r in checks):.3g}|"
    row += f"{max(r['rounded_constraint'] for r in checks):.3g}|{mean(r['rounded_orth'] for r in checks):.3g}|"
    row += f"{sum(r['rounded_descent']>0 for r in checks)}/135|{sep:+.4f}|"
    lines.append(row+"|".join(f"{v:+.2f}" for v in loss)+"|")
(root/"results/geometry.md").write_text("\n".join(lines)+"\n")
print("\n".join(lines[-3:]))
