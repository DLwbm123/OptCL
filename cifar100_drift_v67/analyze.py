from pathlib import Path
import json
from statistics import mean

here = Path(__file__).resolve().parent
data = json.loads((here/"results/diagnostic.json").read_text())
ref = json.loads((here.parent/"cifar100_transport_v62/results/316100-dual.json").read_text())
assert len(data["records"])==3*45
for k,rows in data["matrices"].items():
    assert rows==ref["matrices"][k] and len(rows)==10
print("Matched all 220 cells")
lines = ["# 对旧组未来表示和预测的估计","",
         "特征误差为单位向量的平方距离均值。分数误差为去掉类别公共项后每张图分数平方误差之和的均值。"
         "预测一致和证书使用共同的类内运输分类器，最后一列使用各自的分类器。","",
         "|阶段|规则|特征误差|分数误差|预测一致 %|可证一致 %|各自旧组正确 %|",
         "|---:|---|---:|---:|---:|---:|---:|"]
for stage in range(2,11):
    for key in ("unit","within","whole"):
        items = [r for r in data["records"] if r["time"]==stage and r["rule"]==key]
        assert len(items)==stage-1
        feat,score,same,cert = [mean(r[k] for r in items) for k in ("feature","score","same","certified")]
        old = mean(v["seen"] for v in data["matrices"][key][stage-1][:-1])
        lines.append(f"|{stage}|{key}|{feat:.6f}|{score:.6f}|{100*same:.2f}|{100*cert:.2f}|{old:.2f}|")
print("\n".join(lines[-3:]))
(here/"results/tables.md").write_text("\n".join(lines)+"\n")
