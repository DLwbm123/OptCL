"""Show the acquisition and retention terms of the four-domain AP difference."""
import csv
from html import escape
import math
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree

out = Path(__file__).resolve().parent / "results"


def rows(name):
    with (out / (name + ".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def values(row):
    components = float(row["learn"]), -0.75 * float(row["end_loss"]), float(row["ap"])
    assert abs(sum(components[:2]) - components[2]) < 2e-6
    return components


def label(value):
    return f"{value:+.2f}".replace("-", "−") if abs(value) >= 0.005 else "0.00"


def make():
    names = {"proposal": "原提议", "random": "同谱随机", "endpoint": "仅用端点"}
    detail, totals = rows("seeds"), rows("summary")
    assert len(detail) == 18 and len(totals) == 3
    bound = max(abs(v) for row in detail for v in values(row))
    limit = max(2, math.ceil(bound * 1.08))
    ink, sub, muted = "#132f46", "#445e70", "#bfd1dc"
    blue, ochre = "#006960", "#9e4729"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="540" viewBox="0 0 1240 540" role="img" aria-labelledby="title desc">',
        '<title id="title">DeiT-Tiny 方向对照的终点平均准确率分解</title>',
        '<desc id="desc">四域平均首学差加上旧域保持贡献等于 AP 差。每条短线表示六颗训练种子的均值，圆点表示每颗种子的配对差，正值有利于真实历史。</desc>',
        '<rect width="1240" height="540" fill="#fff"/>',
        '<g font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">'
    ]

    def text(x, y, s, size=17, color=ink, weight=400, anchor="start"):
        parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}" font-weight="{weight}">{escape(str(s))}</text>')

    def line(x, y, u, v, color=muted, width=1):
        parts.append(f'<path d="M{x},{y} L{u},{v}" stroke="{color}" stroke-width="{width}"/>')

    text(36, 46, "首学与旧域保持各贡献了多少", 28, weight=700)
    text(36, 80, "PACS  ·  DeiT-Tiny  ·  无回放  ·  真实历史减对照，单位为百分点  ·  每列正值均有利于真实历史", 18, sub)
    parts.append('<rect x="32" y="104" width="1176" height="44" rx="5" fill="#eff4f7"/>')
    text(51, 132, "方向对照", 17, sub, 600)
    for x, headline in zip([310, 665, 1020], ["四域平均首学差", "旧域保持贡献", "终点 AP 差"]):
        text(x, 132, headline, 17, sub, 600, "middle")
    for x, sign in [(485, "+"), (840, "=")]:
        text(x, 134, sign, 24, sub, 600, "middle")
    for j in range(3):
        left = 166 + j * 355
        for tick in [-limit, 0, limit]:
            x = left + 113 * (1 + tick / limit)
            line(x, 183, x, 440, sub if tick == 0 else muted, 1.5 if tick == 0 else 1)
            text(x, 174, str(tick).replace("-", "−"), 15, sub, 400, "middle")
    for i, (rule, name) in enumerate(names.items()):
        group = sorted((r for r in detail if r["against"] == rule), key=lambda r: r["seed"])
        assert len(group) == len({r["seed"] for r in group}) == 6
        expected = values(next(r for r in totals if r["against"] == rule))
        y = 225 + i * 86
        text(51, y + 6, name, 18, weight=600)
        line(36, y + 43, 1204, y + 43, "#dfe8ee")
        for j, samples in enumerate(zip(*(values(r) for r in group))):
            center = 279 + j * 355
            avg = mean(samples)
            assert abs(avg - expected[j]) < 2e-6
            for k, v in enumerate(samples):
                x = center + 113 * v / limit
                cy = y + (k - 2.5) * 8
                col = blue if v >= 0 else ochre
                parts.append(f'<circle cx="{x:.2f}" cy="{cy:.1f}" r="4.5" fill="{col}" opacity=".70"><title>{group[k]["seed"]}  {label(v)}</title></circle>')
            x = center + 113 * avg / limit
            line(x, y - 27, x, y + 27, ink, 2.8)
            text(center + 185, y + 6, label(avg), 18, blue if avg >= 0 else ochre, 700, "end")
    text(36, 478, "每个圆点表示一颗种子在正反域序上的均值，深色竖线与右侧数字表示六颗种子的均值。", 17, sub)
    text(36, 510, "旧域保持贡献等于旧三域净下降差乘以 −3/4。对照与真实历史匹配各自当前状态的可实现步长和梯度内积。", 17, sub)
    parts.append("</g></svg>")
    svg = "\n".join(parts)
    ElementTree.fromstring(svg)
    (out / "decomposition.svg").write_text(svg + "\n", encoding="utf-8")


if __name__ == "__main__":
    make()
