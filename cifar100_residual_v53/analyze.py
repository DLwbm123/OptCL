from pathlib import Path
import json
from statistics import mean

folder = Path(__file__).resolve().parent/"results"
lines = ["# 梯度和跨组错误","",
         "各分支采集每轮首批，n=150。附加量按反传的实际低精度梯度差复原。"
         "正交误差是它与原特征梯度夹角余弦的绝对值。均值分量按批内恒定矩阵的投影范数占比。"
         "末三列采用 v45 的分解，单位为百分点。","",
         "|方案|平均范数比|平均正交误差|平均均值分量|见证下降余弦|表征|重拟合|竞争|",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
for arm in ("centered","uncentered","current","unlocked"):
    d = json.loads((folder/f"316100-{arm}.json").read_text())
    logs = [r for t in d["stages"] for r in t["checks"]]
    assert len(logs)==150
    vals = [mean(r[k] for r in logs) for k in ("relative","orth","bias","cosine")]
    change = [sum(r[k] for r in d["shifts"]["unit"])/45 for k in ("feature","refit","competition")]
    assert abs(sum(change)+d["endpoints"]["unit"]["bwt"])<1.e-8
    lines.append(f"|{arm}|"+"|".join(f"{x:.4f}" for x in vals)+"|"+"|".join(f"{v:+.2f}" for v in change)+"|")
(folder/"geometry.md").write_text("\n".join(lines)+"\n")
print("\n".join(lines[-4:]))
