"""Show matched differences by held-out split. No test scores enter this plot."""
from csv import DictReader, DictWriter
from decimal import Decimal, ROUND_HALF_UP
from html import escape
from math import ceil
from pathlib import Path

here = Path(__file__).resolve().parent
out = here / "results"
sources = {
    171: "matrix_retention", 172: "matrix_channels", 174: "matrix_mean",
    175: "matrix_velocity", 176: "matrix_scale", 177: "matrix_capacity",
    179: "matrix_concordance",
}
columns = ("ap", "old", "learn", "last")
labels = ("最终 AP", "旧四组终点", "新组首学", "末组终点")
groups = [
    ("原开发划分", 171, [
        (171, "path", "v169 路径保护"),
        (172, "signed", "v172 有符号回返"),
        (174, "mean", "v174 输入均值约束"),
        (175, "empty", "原步幅 · 无历史"),
        (175, "rms", "v175 统一步幅"),
        (175, "both", "v175 统一步幅与动量"),
        (177, "motion", "v177 历史分配"),
        (179, "paired", "v179 相邻梯度回归"),
    ]),
    ("更换种子和留出图像", 176, [
        (176, "rms", "v176 统一步幅复核"),
        (176, "linear", "v176 等幅普通梯度"),
    ])
]


def row(version, rule):
    path = here.parent / f"{sources[version]}_v{version}" / "results" / "summary.csv"
    with path.open() as f:
        r, = (z for z in DictReader(f) if z["rule"] == rule)
    values = [Decimal(r["full" if version != 179 and k == "old" else k]) for k in columns]
    assert abs(5*values[0] - (4*values[1]+values[3])) < Decimal("0.00001")
    return values


def fmt(x, sign=True):
    s = str(abs(x).quantize(Decimal(".01"), rounding=ROUND_HALF_UP))
    return ("−" if x < 0 else "+" if x > 0 and sign else "") + s


def render():
    data = []
    for desc, v, cohort in groups:
        base = row(v, "reference")
        for i, rule, name in cohort:
            delta = [x-y for x, y in zip(row(i, rule), base)]
            data.append(dict(split=desc, version=i, rule=rule, name=name, **dict(zip(columns, delta))))
    with (out/"comparison.csv").open("w", newline="") as f:
        writer = DictWriter(f, list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    ink, muted, teal, orange = "#102d43", "#456077", "#007463", "#ae4621"
    art = ['<svg xmlns="http://www.w3.org/2000/svg" width="1380" height="846" viewBox="0 0 1380 846">',
           '<title>CIFAR-10 训练集留出结果相对同划分 FOGO 的百分点变化</title>',
           '<rect width="1380" height="846" fill="#fff"/>',
           '<g font-family="PingFang SC, Microsoft Yahei, Noto Sans CJK SC, sans-serif">']
    def txt(x, y, val, size=20, weight=400, color=ink, anchor="start"):
        art.append(f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" '
                   f'font-size="{size}" font-weight="{weight}">{escape(str(val))}</text>')
    def rect(x, y, w, h, fill):
        art.append(f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" fill="{fill}"/>')
    txt(36, 53, "CIFAR-10   旧类保持与新类学习", 34, 700)
    txt(36, 91, "训练集留出  /  ResNet-18 与 DER++  /  五组十类  /  各划分两颗种子，按同种子相减后取平均", 19, 400, muted)
    txt(36, 132, "相对 FOGO 的变化", 20, 700)
    txt(36, 159, "单位为百分点", 17, 400, muted)
    limits = [max(1, ceil(max(abs(z[k]) for z in data))) for k in columns]
    pos = [360+265*j for j in range(4)]
    for x, name, limit in zip(pos, labels, limits):
        txt(x+38, 132, name, 21, 700, anchor="middle")
        txt(x+38, 159, f"±{limit} 点", 16, 400, muted, "middle")
    y = 175
    for desc, v, cohort in groups:
        rect(26, y, 1328, 41, "#e9f0f6")
        txt(39, y+28, desc, 19, 700)
        for x, a in zip(pos, row(v, "reference")):
            txt(x+38, y+28, "FOGO  "+fmt(a, False)+"%", 18, 600, muted, "middle")
        y += 41
        for i, z in enumerate(r for r in data if r["split"] == desc):
            emph = z["rule"] in ("paired", "rms")
            if emph:
                rect(26, y, 1328, 45, "#f1f8f6")
            elif i%2:
                rect(26, y, 1328, 45, "#f7f9fb")
            txt(39, y+30, z["name"], 19, 650 if emph else 400)
            for x, k, limit in zip(pos, columns, limits):
                d = z[k]
                color = teal if d >= 0 else orange
                width = 75*float(abs(d))/limit
                rect(x-width if d<0 else x, y+16, width, 13, color)
                rect(x-.6, y+7, 1.2, 31, "#8595a2")
                txt(x+157, y+30, fmt(d), 19, 600, color, "end")
            y += 45
        y += 12
    txt(36, 768, "绿条表示提高，橙条表示下降。每列独立刻度，每组蓝色行列出该划分的对照绝对值。", 18, 400, muted)
    txt(36, 802, "首学为各组刚学完时的十类正确率均值。两种划分使用相同类序，训练集部分重叠，均未使用正式测试集。", 18, 400, muted)
    art.extend(["</g>", "</svg>"])
    (out/"comparison.svg").write_text("\n".join(art)+"\n")


if __name__ == "__main__":
    render()
