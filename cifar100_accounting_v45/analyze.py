"""All quantities in the loss decomposition are percentage points."""
from pathlib import Path
import json

root = Path(__file__).resolve().parent
rows = []
for arm in ("block","vector","scalar","adam","frozen"):
    data = json.loads((root/f"results/316100-{arm}.json").read_text())
    for head, values in data["shifts"].items():
        total = {k:sum(row[k] for row in values) for k in values[0]}
        assert len(values)==9 and total["n"]==4500
        loss = [100*total[k]/total["n"] for k in ("feature","refit","competition")]
        assert abs(sum(loss)+data["endpoints"][head]["bwt"])<1e-10
        verify = [100*total[k]/total["birth"] for k in ("cert2","certinf","retained")]
        rows.append(f"|{arm}|{head}|"+"|".join(f"{v:.2f}" for v in loss+[sum(loss)]+verify)+"|")
    if arm in ("block", "scalar", "adam"):
        folder, label = {"block":("cifar100_secant_v40","memory"),
                         "scalar":("cifar100_innovation_v39","adaptive"),
                         "adam":("cifar100_innovation_v39","adam")}[arm]
        known = json.loads((root.parent/folder/f"results/316100-{label}.json").read_text())
        for h,m in data["matrices"].items():
            assert m==known["matrices"][h]
    if arm=="frozen":
        historical = json.loads((root.parent/"cifar100_joint_v38/results/316100-fixed.json").read_text())
        assert data["matrices"]["unit"]==historical["matrices"]["unit"]
lines = ["# 从学完当组到结束，准确率下降的来源", "",
         "正值为损失，负值为收益。三个分项以 4,500 张前九组开发图作分母，单位为百分点。"
         "末三列以当初正确的样本为分母，比较只改变表示且只在当时可见类别中竞争时的保持率。"
         "前两列证书基于每个样本中心化后的分数变化及初始边际。", "",
         "|更新|输出|表征|重拟合|新类竞争|−BWT|二范数证书 %|无穷范数证书 %|实际保持 %|",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|", *rows]
(root/"results/decomposition.md").write_text("\n".join(lines)+"\n")
print("\n".join(rows))
