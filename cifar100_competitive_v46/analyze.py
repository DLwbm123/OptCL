"""Group-wise checks and diagnostic fit. Development only."""
from pathlib import Path
import json
from statistics import mean

folder = Path(__file__).resolve().parent/"results"
data = lambda arm: json.loads((folder/f"316100-{arm}.json").read_text())
prior = json.loads((folder.parent.parent/"cifar100_secant_v40/results/316100-memory.json").read_text())
for head,matrix in data("control")["matrices"].items():
    assert prior["matrices"][head]==matrix
lines = ["# 跨组分数的局部预测与真实重拟合","",
         "各比较点均以当时的入口岭解作为 1。实际重拟合使用真实写回后的当前特征和未移动的历史统计。"
         "数字为 135 个单步比值的平均，每步入口特征随前序训练结果变化。方向命中只比较严格大于一与否。","",
         "|方案|原解预测 >1|启用约束|预测|实际|实际 >1|预测方向命中|平均比例|最大可算对偶间隙|",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for arm in ("control","guard","balanced"):
    state = data(arm)
    checks = [c for s in state["stages"][1:] for c in s["checks"]]
    assert len(checks)==135
    pred = [sum(r["predicted"])/sum(r["initial"]) for r in checks]
    obs = [sum(r["observed"])/sum(r["initial"]) for r in checks]
    gaps = [r["gap"] for r in checks if r["gap"] is not None]
    assert max(abs(p-c["predicted_ratio"]) for p,c in zip(pred,checks))<1.e-8
    if arm!="control":
        assert max(pred)<=1.+1.e-7
    lines.append(f"|{arm}|{sum(c['unrestricted']>1.+1.e-8 for c in checks)}|"
                 f"{sum(c['dual']>1.e-10 for c in checks)}|{mean(pred):.5f}|{mean(obs):.5f}|"
                 f"{sum(v>1.+1.e-8 for v in obs)}|"
                 f"{sum((x>1.+1.e-8)==(y>1.+1.e-8) for x,y in zip(pred,obs))}|"
                 f"{mean(mean(c['a']) for c in checks):.4f}|{max(map(abs,gaps)):.2e} ({len(gaps)}/135)|")
(folder/"risk.md").write_text("\n".join(lines)+"\n")
print("\n".join(lines[-3:]))
