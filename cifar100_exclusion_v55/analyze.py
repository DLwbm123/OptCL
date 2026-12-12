import json
from statistics import mean
from pathlib import Path

folder = Path(__file__).resolve().parent/"results"
lines = ["# 新行误响应和真实错分","",
         "前两列比较同一次真实写回特征上的两个头解。在历史特征坐标上，"
         "先计算旧任务响应能量，再除以相应头在当前任务的响应能量。第三列直接计算旧能量之比。"
         "最后两列为新类加入造成的精度下降，单位为百分点。","",
         "|更新|普通解旧/新|保护解旧/新|保护/普通旧能量|拟合误差|原始头竞争损失|联合读出竞争损失|",
         "|---|---:|---:|---:|---:|---:|---:|"]
for name in ("both","decision","transfer"):
    r = json.loads((folder/f"316100-{name}.json").read_text())
    checks = [c for s in r["stages"][1:] for c in s["checks"]]
    assert len(checks)==135
    ratio = [mean(c[a+"_old"]/c[a+"_new"] for c in checks) for a in ("standard","protected")]
    effect = [mean(c["protected_old"]/c["standard_old"] for c in checks),mean(c["fit"] for c in checks)]
    comp = [sum(c["competition"] for c in r["shifts"][k])/45 for k in ("raw","unit")]
    lines.append(f"|{name}|"+"|".join(f"{val:.4f}" for val in ratio+effect)+
                 "|"+"|".join(f"{x:.2f}" for x in comp)+"|")
(folder/"energy.md").write_text("\n".join(lines)+"\n")
print("\n".join(lines[-3:]))
