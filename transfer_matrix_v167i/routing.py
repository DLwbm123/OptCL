"""Descriptive follow-up only. Run after the predeclared complete analysis."""
from fractions import Fraction
from statistics import mean
from analyze import dump
from chart import Figure, fmt, ink, muted, labels
from scoring import cfg, get, names, pair


def routing(model):
    # The diagonal measures predicting any class in the correct group.
    # It includes predictions that missed the true class within that group.
    streams = [pair(model, i)[:2] for i in range(4)]
    n = cfg["official"]["size_eval"]
    tables = []
    rows = []
    for a, arm in enumerate(names):
        table = [[Fraction(100 * sum(p[a]["confusion"][i][j] for p in streams), 4*n)
                  for j in range(10)] for i in range(10)]
        for i, line in enumerate(table):
            assert sum(line) == 100
            counts = [p[a]["stages"][-1]["counts"][i] for p in streams]
            hits = Fraction(100 * sum(c["seen"] for c in counts), 4*n)
            within = Fraction(100 * sum(c["within"] for c in counts), 4*n)
            assert hits <= line[i] and hits <= within
            rows.append(dict(model=model, arm=arm, group=i+1, correct=hits, within=within,
                             lost=within-hits, correct_group=line[i], later=sum(line[i+1:]),
                             **{f"predicted_{j+1}": value for j, value in enumerate(line)}))
        tables.append(table)
    return tables, rows


def shade(v):
    value = float(v)/100
    a, b = (244, 248, 251), (9, 62, 103)
    return "#" + "".join(f"{round((1-value)*i+value*j):02x}" for i,j in zip(a,b))


def panel(f, m, a, model, table):
    x, y = 87+605*a, 197+467*m
    last = mean(line[-1] for line in table[:-1])
    f.text(x-49, y-57, cfg["architectures"][model]+"   /   "+labels[a], 22, bold=True)
    f.text(x+510, y-57, "旧组判为 T10   "+fmt(float(last))+"%", 18, muted, "end")
    for j in range(10):
        f.text(x+25.5+51*j, y-14, f"T{j+1}", 16, muted, "middle")
    for i, line in enumerate(table):
        f.text(x-12, y+23+34*i, f"T{i+1}", 16, muted, "end")
        for j, v in enumerate(line):
            u,h = x+51*j,y+34*i
            edge = "#008472" if i==j else "#FFFFFF"
            f.lines.append(f'<rect x="{u}" y="{h}" width="50" height="33" rx="2" '
                           f'fill="{shade(v)}" stroke="{edge}" stroke-width="1.6"/>')
            f.text(u+25,h+22,f"{float(v):.1f}",15,"#FFFFFF" if v>53 else ink,"middle",i==j)


def main():
    decision = get("decision.json")
    assert decision["official_completed"] and set(decision["results"])==set(cfg["models"])
    f = Figure("学完十个任务后，预测落在哪一组？",1110)
    f.text(36,80,"行是真实类别组，列是联合预测落入的类别组，每行合计 100%。深色表示比例更高。",18,muted)
    all_rows = []
    for m,model in enumerate(cfg["models"]):
        tables,rows = routing(model)
        all_rows.extend(rows)
        for a,t in enumerate(tables):
            panel(f,m,a,model,t)
    f.text(36,1053,"绿框表示组别判断正确，包含组内错分。右上角统计分母为前九组全部样本。",17,muted)
    f.text(36,1082,"同一架构的四个类序与种子组合等权平均。图内保留一位小数，显示值加总可能有舍入误差。",17,muted)
    dump("routing",all_rows)
    f.write("routing.svg")


if __name__=="__main__":
    main()
