"""Collect full-trajectory and equal-threshold paired results."""
import json
from pathlib import Path
from statistics import mean
import sys

import numpy as np

from metrics import endpoints, gates, match


def collect(folder, key, seeds):
    records = []
    for seed in seeds:
        for old in (0, 1):
            path = folder / f"{seed}-{old}.json"
            result = json.loads(path.read_text())
            rows = result["rows"]
            assert len(rows) == 15 and result["old"] == old and result["seed"] == seed
            stats = endpoints(rows)
            with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
                y = data["y"]
                assert (np.bincount(y) == 50).all() and len(np.unique(data["ids"])) == 1000
                for arm in ("raw", key):
                    pred = data[arm].argmax(1)
                    assert [int((pred[s] == y[s]).sum()) / 5 for s in (y < 10, y >= 10)] == stats[arm][:2]
                if seed == 316100:
                    assert stats["raw"][1] == (89., 79.6)[old]
                matched = match(y, data["raw"], data[key], stats["raw"][1])
            records.append(dict(seed=seed, old=old, stats=stats, matched=matched,
                                delta=[round(a - b, 8) for a, b in zip(stats[key], stats["raw"])],
                                changed_within=sum(r["changed_within"] for r in rows),
                                write_seconds=result["write_seconds"], seconds=sum(r["seconds"] for r in rows)))
    return dict(candidate=key, gates=gates(records), records=records)


def render(summary):
    scores = summary["gates"]
    lines = ["## 原始预测与等门槛复核", "",
             "按开发门槛判定，直接预测%s，两侧均用开发标签选择常数偏移的诊断%s。"
             % tuple("通过" if scores[k] else "未通过" for k in ("raw_pass", "matched_pass")), "",
             "|种子|顺序|分支|旧类末轮 %|新类末轮 %|新类轮均 %|", "|---:|---|---|---:|---:|---:|"]
    for record in summary["records"]:
        name = ("T1→T2", "T2→T1")[record["old"]]
        for key, stats in record["stats"].items():
            lines.append(f'|{record["seed"]}|{name}|{key}|' + "|".join(f"{x:.2f}" for x in stats) + "|")
    lines += ["", "同一种子先对两个顺序取平均。多种子时括号内为以种子为单位的 95% t 区间。", ""]
    for label, effect in zip(("旧类末轮", "新类末轮", "新类轮均"), scores["effect"]):
        extra = f"（{effect[1]:+.2f}, {effect[2]:+.2f}）" if len(effect) == 3 else ""
        lines.append(f"- {label}差 {effect[0]:+.2f} pp{extra}")
    lines += ["", "相对每个顺序原始 Adam 的新类准确率设置三个门槛。两方在达到新类门槛的点中分别取最高旧类准确率。"
              "表中为候选减 Adam，单位 pp。", "", "|顺序|−1 pp|原门槛|+1 pp|", "|---|---:|---:|---:|"]
    for name, row in zip(("T1→T2", "T2→T1"), scores["matched_by_order"]):
        lines.append(f"|{name}|" + "|".join("不可达" if v is None else f"{v:+.2f}" for v in row) + "|")
    seconds = mean(r["seconds"] for r in summary["records"])
    write = mean(r["write_seconds"] for r in summary["records"])
    changes = sum(r["changed_within"] for r in summary["records"])
    lines += ["", f"单条训练平均 {seconds:.2f} 秒，边界统计平均 {write:.2f} 秒。训练时长含在线观测，评估另计。"
              f"各分支对新类内部胜出类别的改动共 {changes} 次。"
              "原始记录含每轮结果，汇总文件含实际可达的匹配点及偏移值。"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "results"
    candidate = sys.argv[2] if len(sys.argv) > 2 else "transport"
    seeds = sorted({int(f.stem.split("-")[0]) for f in folder.glob("??????-?.json")})
    summary = collect(folder, candidate, seeds)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    (folder / "tables.md").write_text(render(summary))
    print(render(summary))
