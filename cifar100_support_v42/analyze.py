"""Compare energy predictions on the exact same proposed updates."""
import json
from statistics import mean
import math
from pathlib import Path

heads = ("local", "support", "isotropic")
lines = ["# 旧开发图上的位移诊断", "", "每条训练轨迹只在第二至第十任务最后一次提议上检查。"
         "误差为预测能量和旧开发图实测能量之比取自然对数后的绝对值。比较均使用行内同一次提议。"
         "保留比例取该版本全部 150 个决策的平均值。", "",
         "|训练轨迹|保留比例|当前分布误差|历史分布误差|各向同性误差|历史优于当前次数|", "|---|---:|---:|---:|---:|"]
folder = Path(__file__).parent / "results"
for arm in heads:
    data = json.loads((folder / f"316100-{arm}.json").read_text())
    cases = [r["checks"][-1] for r in data["stages"][1:]]
    assert len(cases)==9 and all(c["observed"] > 0 for c in cases)
    error = {key: [abs(math.log(c[key]/c["observed"])) for c in cases] for key in heads}
    rate = mean(c["fraction"] for r in data["stages"] for c in r["checks"])
    count = sum(a<b for a,b in zip(error["support"], error["local"]))
    lines.append(f"|{arm}|{rate:.3f}|" + "|".join(f"{mean(error[k]):.3f}" for k in heads) + f"|{count}/9|")
(folder / "drift.md").write_text("\n".join(lines)+"\n")
print("\n".join(lines[-3:]))
