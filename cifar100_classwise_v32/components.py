"""Report the paired 2x2 comparison on existing runs. Only the raw comparison is primary."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "cifar100_transport_v26"))
from metrics import interval


def read(folder, model, head):
    scores = []
    for seed in range(316801, 316807):
        for order in (0, 1):
            path = folder / f"{seed}-{order}-{model}.json"
            data = json.loads(path.read_text())
            assert (data["seed"], data["old"]) == (seed, order)
            rows = [r["accuracy"][head] for r in data["rows"]]
            scores.append([[r["old"], r["new"]] for r in rows])
    return np.asarray(scores).reshape(6, 2, 15, 2)


def components(folder):
    arms = [("adam", "raw"), ("live", "raw"), ("adam", "standard"), ("live", "standard")]
    summaries = {}
    labels = ["旧类末轮", "新类末轮", "新类轮均", "两组末轮均值"]
    table = ["# 组合辅助分析", "",
             "所有分支采用同一组确认种子。raw 为原始分类头，standard 为 v27 训练流修正。"
             "同一骨干的两种输出来自同一条训练轨迹。", "",
             "|骨干更新与输出|" + "|".join(t + " %" for t in labels) + "|", "|---|---:|---:|---:|---:|"]
    for arm, head in arms:
        raw = read(folder, arm, head).mean(axis=1)
        summary = np.column_stack((raw[:, -1], raw[:, :, 1].mean(1), raw[:, -1].mean(1)))
        key = f"{arm}-{head}"
        summaries[key] = summary
        table.append(f"|{key}|" + "|".join(f"{v:.3f}" for v in summary.mean(0)) + "|")
    table += ["", "以下均为配对差和 95% t 区间，单位为百分点。每种子内先平均两个顺序。"
              "只有首行用于验收，其他比较用于区分组件作用，未经多重比较校正。", "",
              "|比较|" + "|".join(labels) + "|", "|---|---:|---:|---:|---:|"]
    for a, b in [("live-raw", "adam-raw"), ("live-standard", "adam-standard"),
                 ("adam-standard", "adam-raw"), ("live-standard", "adam-raw")]:
        entries = []
        for column in (summaries[a] - summaries[b]).T:
            mu, lo, hi = interval(column.tolist())
            entries.append(f"{mu:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        table.append(f"|{a} 减 {b}|" + "|".join(entries) + "|")
    (folder / "components.md").write_text("\n".join(table) + "\n")


if __name__ == "__main__":
    components(ROOT / "confirmation")
