"""Compute exact scalar-offset tradeoffs and render the development-set report."""
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "results"
SOURCE = ROOT.parent / "cifar100_pycil_v23"
METHODS = {"adam": "Adam", "soft": "20% spectral budget"}
ORDERS = ("T1→T2", "T2→T1")
TARGETS = (89.0, 79.6)


def curve(y, logits):
    scores = logits.astype(np.float64)
    winners_old = scores[:, :10].argmax(1)
    winners_new = 10 + scores[:, 10:].argmax(1)
    gaps = scores[:, :10].max(1) - scores[:, 10:].max(1)
    cuts = np.unique(gaps)
    # At each breakpoint the old group wins the tie. Midpoints cover every
    # distinct decision pattern, including the two constant-group extremes.
    offsets = np.unique(np.r_[cuts[0] - 1, (cuts[1:] + cuts[:-1]) / 2, cuts[-1] + 1, 0.0])
    rows = []
    for offset in offsets:
        pred = np.where(gaps < offset, winners_new, winners_old)
        acc = [100 * int(np.sum((pred == y) & side)) / int(side.sum()) for side in (y < 10, y >= 10)]
        rows.append((float(offset), *acc))
    zero = next(r for r in rows if r[0] == 0)
    direct = scores.argmax(1)
    assert all(zero[i] == 100 * (direct[side] == y[side]).sum() / side.sum()
               for i, side in enumerate((y < 10, y >= 10), 1))
    assert all(a[1] >= b[1] and a[2] <= b[2] for a, b in zip(rows, rows[1:]))
    return rows, zero


def best(rows, target):
    return max((r for r in rows if r[2] >= target), key=lambda r: (r[1], r[2], -abs(r[0])))


def main():
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    csv_rows, matches, checks = [], [], []
    main_deltas, near_deltas = [], []
    for order, (name, target) in enumerate(zip(ORDERS, TARGETS)):
        identity = None
        trajectories = {}
        for arm, label in METHODS.items():
            with np.load(RAW / f"{order}-{arm}.npz", allow_pickle=False) as data:
                y, logits = data["y"], data["logits"]
                assert logits.shape == (1000, 20) and np.isfinite(logits).all()
                assert np.all(np.bincount(y, minlength=20) == 50)
                ids = np.stack((data["ids"], y))
                assert np.unique(ids[0]).size == 1000
                if identity is not None:
                    assert np.array_equal(ids, identity)
                identity = ids
                rows, zero = curve(y, logits)
            trajectories[arm] = rows
            csv_rows.extend((name, arm, *r) for r in rows)
            previous = SOURCE / "results" / f"{order}-{arm}.json"
            if not previous.exists():
                previous = SOURCE / previous.name
            ref = json.loads(previous.read_text())["curve"][-1]
            checks.append((name, arm, *zero[1:], ref["old"]["seen"], ref["new"]["seen"]))
            color = "#16687c" if arm == "adam" else "#b74624"
            for ax in axes[:, order]:
                ax.plot([r[2] for r in rows], [r[1] for r in rows], label=label, color=color, lw=1.7)
                ax.scatter(zero[2], zero[1], color=color, s=36, zorder=3)
        for ax in axes[:, order]:
            ax.axvline(target, color="0.6", linestyle=":", lw=0.8)
            ax.grid(alpha=.18)
            ax.set_xlabel("New-class accuracy (%)")
            ax.set_ylabel("Old-class accuracy (%)")
        axes[0, order].set(title=f"{name}   |   all offsets", xlim=(0, 100), ylim=(0, 100))
        axes[0, order].legend(loc="lower left", fontsize=9)
        axes[1, order].set(title=f"Near {target}% new-class accuracy", xlim=(target-3, target+3))
        zoom = [r[1] for rows in trajectories.values() for r in rows if abs(r[2]-target) <= 3]
        axes[1, order].set_ylim(max(0, min(zoom)-2), min(100, max(zoom)+2))
        for delta_target in (-1, 0, 1):
            threshold = round(target + delta_target, 1)
            adam, soft = [best(trajectories[arm], threshold) for arm in METHODS]
            delta = round(soft[1] - adam[1], 2)
            (main_deltas if delta_target == 0 else near_deltas).append(delta)
            matches.append((name, threshold, adam, soft, delta))

    with (RAW / "curves.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("order", "arm", "new_offset", "old_acc", "new_acc"))
        writer.writerows(csv_rows)
    fig.savefig(ROOT / "curves.png", dpi=165)
    plt.close(fig)
    passed = min(main_deltas) > 0 and mean(main_deltas) >= 2 and min(near_deltas) > 0
    lines = ["# 固定新类准确率时的旧类保持", "",
             f"按预设的两顺序判据，20% 谱预算{'通过' if passed else '未通过'}。"
             f"主目标下旧类相对 Adam 的正序差为 {main_deltas[0]:+.2f} pp，反序差为 {main_deltas[1]:+.2f} pp，"
             f"等权平均 {mean(main_deltas):+.2f} pp。", "",
             "|顺序|新类门槛 %|Adam 旧 / 实际新 %|谱预算旧 / 实际新 %|旧类差 pp|",
             "|---|---:|---:|---:|---:|"]
    for name, threshold, a, s, delta in matches:
        lines.append(f"|{name}|{threshold:.1f}|{a[1]:.1f} / {a[2]:.1f}|{s[1]:.1f} / {s[2]:.1f}|{delta:+.2f}|")
    lines += ["", "主目标为正序 89.0%、反序 79.6%。上下各 1 pp 用于检查优势是否局限于单点。每个任务各 500 张开发图，"
              "每个顺序和方法独立选偏移，取满足新类门槛的最高旧类准确率。曲线是使用开发标签的标量校准上限。", "",
              "![两种方法的完整旧新类曲线和目标邻域](curves.png)", "",
              "点为偏移零，竖线为主目标。线段连接相邻的可实现点，表中仅使用实际可实现的点。", "",
              "## 零偏移复核", "", "|顺序|方法|本次旧 / 新 %|v23 旧 / 新 %|", "|---|---|---:|---:|"]
    for name, arm, o, n, prev_o, prev_n in checks:
        lines.append(f"|{name}|{METHODS[arm]}|{o:.1f} / {n:.1f}|{prev_o:.1f} / {prev_n:.1f}|")
    lines += ["", "一个种子、两个顺序，评估对全部 20 类统一预测。复用正序 Adam 末轮权重，其余三支从 v23 前缀续训。"
              "训练参数、门槛和控制条件见[协议](protocol.md)。[全部可达曲线点](results/curves.csv)。"
              "四份 npz 保存开发样本行号、按任务顺序映射的标签及 20 列 logits，供独立复算。"]
    (ROOT / "report_zh.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
