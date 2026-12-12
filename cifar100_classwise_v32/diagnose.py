"""Partition errors from the saved predictions without retraining or offset selection."""
import json
from pathlib import Path
from statistics import mean

import numpy as np


def partition(scores, labels, side):
    rows = labels // 10 == side
    assert rows.sum() == 500
    x, y = scores[rows], labels[rows]
    global_choice = x.argmax(1)
    local_correct = (x[:, side * 10:side * 10 + 10].argmax(1) + 10 * side == y)
    correct = global_choice == y
    cross = global_choice // 10 != side
    lost = local_correct & cross
    assert np.array_equal(local_correct, correct | lost)
    return [int(v.sum()) / 5 for v in (correct, local_correct, lost, cross)]


def diagnose(folder, arm="live"):
    pairs = json.loads((folder / "summary.json").read_text())[arm + "-raw"]["records"]
    stats = {}
    residuals = []
    for r in pairs:
        prefix = f'{r["seed"]}-{r["old"]}-'
        for name in ("adam", arm):
            key = prefix + name
            log = json.loads((folder / (key + ".json")).read_text())
            assert len(log["rows"]) == 15
            if name == arm:
                assert len(log["checks"]) == 20
                residuals.extend(log["checks"])
            with np.load(folder / (key + ".npz")) as z:
                for side in (0, 1):
                    metrics = partition(z["raw"], z["y"], side)
                    assert metrics[0] == r["original" if name == "adam" else "current"][side]
                    stats.setdefault((side, name), []).append(metrics)
    lines = ["# 末轮错分来源", "",
             "每个顺序旧类与新类各 500 张开发图，先按图计数，再等权平均。均用原始 20 类分数。"
             "组内正确率只在真值所属的十类中比较。下表第三项指组内可答对、加入另一组后被抢走的比例。"
             "统一准确率等于组内正确率减去这一项。跨组总错误还包括组内本来就会答错的样本。", "",
             "|样本|方法|统一准确率 %|组内正确率 %|组内正确但跨组错 %|跨组总错误 %|",
             "|---|---|---:|---:|---:|---:|"]
    for side, label in enumerate(("旧类", "新类")):
        table = []
        for name in ("adam", arm):
            table.append([mean(x) for x in zip(*stats[side, name])])
            lines.append(f"|{label}|{name}|" + "|".join(f"{x:.2f}" for x in table[-1]) + "|")
        lines.append(f"|{label}|差值 pp|" + "|".join(f"{y-x:+.2f}" for x, y in zip(*table)) + "|")
    lines += ["", f"真实训练共核对 {len(residuals)} 个首步卷积更新。"]
    for key in ("new_leak", "old_ratio", "repair_ratio"):
        values = [check[key] for check in residuals]
        assert all(np.isfinite(values))
        lines.append(f"- {key} 的均值为 {mean(values):.7f}，最大值为 {max(values):.7f}。")
    lines += ["", "三项依次为修正量作用于新类单位化列的范数除以 Adam 步长、"
              "旧类基上修正后的响应范数除以修正前范数、修正量范数除以 Adam 步长。"
              "这些首步检查用于核对实现，不推断后续每一步或网络输出的性质。"]
    content = "\n".join(lines) + "\n"
    (folder / "errors.md").write_text(content)
    print(content)


if __name__ == "__main__":
    diagnose(Path(__file__).resolve().parent / "confirmation")
