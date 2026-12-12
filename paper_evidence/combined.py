"""Place the two classifiers side by side without pooling either study."""
from pathlib import Path
from statistics import mean, stdev
import math
import csv
import json
import subprocess
import sys

from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.lib.colors import HexColor

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from cifar100_combinations_v102.render import register, COLORS

DEST = ROOT / "shuffled"
COMBO = ROOT.parent / "cifar100_combinations_v103"
BASE = ROOT.parent / "cifar100_official_v56"
ALGS = {"adam": "Adam", "muon": "Muon", "fogo": "FOGO", "dual": "OptCL"}
HEADS = ("raw", "within")
METRICS = ("acc", "af", "plasticity", "old", "last")
GROUPS = ("Base", "EWC", "DER++")
WIDTHS = (93, 90) + (122, 122, 63, 62, 64) * 2
M = 15
W, H = 2*M+sum(WIDTHS), 502
HEAD = ("AP (%) ↑", "AF (pp) ↓", "Initial ↑", "Old ↑", "Last ↑")


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def paired_table():
    no_extra = json.loads((BASE / "lock.json").read_text())["cohorts"]["shuffled"]
    combo = json.loads((COMBO / "lock.json").read_text())
    p = set(map(tuple, no_extra["pairs"]))
    q = {(o, s) for o in combo["orders"] for s in combo["seeds"]}
    assert len(p) == 12 and len(q) == 6 and p.isdisjoint(q)
    trials = {"Base": p, "EWC": q, "DER++": q}
    dataset = read(COMBO / "results" / "individual.csv")
    assert len(dataset) == 96
    for row in read(DEST / "cost.csv"):
        if row["arm"] in ALGS:
            dataset.append(dict(row, cl="Base", optimizer=ALGS[row["arm"]]))
    assert len(dataset) == 192
    table = []
    for group in GROUPS:
        for name in ALGS.values():
            result = dict(setting=group, optimizer=name, streams=len(trials[group]))
            for head in HEADS:
                cells = [r for r in dataset if (r["cl"], r["optimizer"], r["head"]) ==
                         (group, name, head)]
                assert len(cells) == result["streams"]
                assert {(int(r["order"]), int(r["seed"])) for r in cells} == trials[group]
                for r in cells:
                    assert math.isclose(float(r["acc"]), .9*float(r["old"])+.1*float(r["last"]),
                                        abs_tol=1e-8)
                for k in METRICS:
                    values = [float(r[k]) for r in cells]
                    assert all(0 <= v <= 100 for v in values)
                    result[head+"_"+k] = mean(values)
                    result[head+"_"+k+"_sd"] = stdev(values)
            table.append(result)
    return table


def display(table):
    for j, row in enumerate(table):
        block = table[j//4*4:j//4*4+4]
        assert all(x["setting"] == row["setting"] for x in block)
        labels = [(row["setting"], 0), (row["optimizer"], 0)]
        for h in HEADS:
            for k in METRICS:
                code = h+"_"+k
                fmt = lambda x: f"{x[code]:.2f}"
                values = sorted({float(fmt(x)) for x in block}, reverse=k!="af")
                rank = values.index(float(fmt(row))) + 1
                s = fmt(row)
                if k in ("acc", "af"):
                    s += f" ± {row[code+'_sd']:.2f}"
                labels.append((s, rank))
        yield labels


def render(table):
    register()
    c = Canvas(str(DEST / "comparison.pdf"), pagesize=(W, H), invariant=1)
    c.setTitle("CIFAR-100 Class-IL | Four optimizers, two classifiers")
    c.setAuthor("OptCL")
    def draw(s, x, y, size, bold=False, color="ink", center=False, under=False, space=W):
        font = "Bold" if bold else "Text"
        width = stringWidth(s, font, size)
        xx = x-width/2 if center else x
        assert xx >= M-1 and xx+width <= W-M+1 and width+4 < space, (s, xx, width, space)
        c.setFillColor(HexColor(COLORS[color]))
        c.setFont(font, size)
        c.drawString(xx, H-y, s)
        if under:
            c.setLineWidth(.6)
            c.setStrokeColor(HexColor(COLORS[color]))
            c.line(xx, H-y-2, xx+width, H-y-2)
        return xx+width
    def fill(y, h, color):
        c.setFillColor(HexColor(COLORS[color]))
        c.rect(M, H-y-h, W-2*M, h, fill=1, stroke=0)
    def rule(y, w=1, l=M, r=W-M):
        c.setStrokeColor(HexColor(COLORS["ink"]))
        c.setLineWidth(w)
        c.line(l, H-y, r, H-y)
    draw("Four optimizers on CIFAR-100 Class-IL", M+1, 25, 20.5, True)
    draw("Official test set    /    ResNet-18    /    10 tasks of 10 classes", W-M-171, 25,
         14.5, color="muted", center=True)
    draw("Each row shows the same trained models under two prediction rules. Compare methods within a training setting and a column.", M+1, 48, 15.5)
    rule(61, 1.35)
    fill(65, 47, "blue")
    for i, name in enumerate(("Native classifier", "Shared statistical readout")):
        l = M + sum(WIDTHS[:2+i*5])
        r = l + sum(WIDTHS[2:7])
        draw(name, (l+r)/2, 82, 16, True, center=True)
        rule(89, .45, l+7, r-7)
    x = M
    for i, (s, w) in enumerate(zip(("Setting", "Optimizer")+HEAD*2, WIDTHS)):
        draw(s, x+(5 if i < 2 else w/2), 105, 14.4, True, center=i>=2, space=w-2)
        x += w
    rule(115, .9)
    for j, labels in enumerate(display(table)):
        y = 118+j*23+7*(j//4)
        ours = labels[1][0] == "OptCL"
        fill(y, 23, "mint" if ours else "shade" if j%4 == 0 else "white")
        x = M
        for i, ((s, rank), w) in enumerate(zip(labels, WIDTHS)):
            draw(s, x+(5 if i < 2 else w/2), y+16, 15.1, rank==1 or (ours and i==1),
                 "green" if ours else "ink", i>=2, rank==2, w-2)
            x += w
        if j in (3, 7):
            rule(y+26.5, .65)
    rule(411, 1.35)
    lines = [
        "Base uses 12 class orders with one seed each, without EWC or replay. EWC and DER++ each use three other orders with two seeds per order.",
        "AP is final accuracy. AF is the mean drop from peak accuracy on tasks 1–9. Both show mean ± sample SD across runs in that setting.",
        "Initial is mean accuracy at first learning. Old and Last are final accuracies on tasks 1–9 and task 10. These three columns show means in percent.",
    ]
    for i, s in enumerate(lines):
        draw(s, M+1, 432+i*17.5, 13.9, color="muted")
    p = draw("Best values are ", M+1, 485, 13.9, color="muted")
    p = draw("bold", p, 485, 13.9, True, "muted")
    p = draw(" and second-best values are ", p, 485, 13.9, color="muted")
    p = draw("underlined", p, 485, 13.9, color="muted", under=True)
    draw(". The supplementary Adam runs for EWC and DER++ used the original matched orders and seeds.", p, 485, 13.9, color="muted")
    c.showPage()
    c.save()


if __name__ == "__main__":
    rows = paired_table()
    render(rows)
    with (DEST / "comparison.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    subprocess.run(["pdftoppm", "-png", "-scale-to", "2200", "-singlefile",
                    str(DEST / "comparison.pdf"), str(DEST / "comparison")], check=True)
    print(len(rows), "rows from", sum(x["streams"] for x in rows), "separate streams")
