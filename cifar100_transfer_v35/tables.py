"""Summarize development runs from the ten lower-triangular accuracy matrices."""
import json
from pathlib import Path
from statistics import mean
import sys


def summary(matrix):
    acc = [[c["seen"] for c in row] for row in matrix]
    assert [len(row) for row in acc] == list(range(1, 11))
    assert all(0 <= x <= 100 for row in acc for x in row)
    return [mean(acc[-1]), mean(mean(row) for row in acc),
            mean(max(row[i] for row in acc[i:])-acc[-1][i] for i in range(9)),
            mean(acc[-1][:-1]), acc[-1][-1], mean(row[-1] for row in acc),
            mean(c["within"] for c in matrix[-1])]


def generate(folder):
    lines = ["# 十任务开发指标", "", "所有数值来自开发集。ACC 为末轮全部类别准确率，AAA 为历次已见类别准确率的均值，"
             "AF 为前九组各自历史最高与最终准确率之差的均值。当前均值指每个任务刚学完在当时已见类别中的准确率均值。"
             "组内列只在真值所属十类内选，不能用作统一预测。", "",
             "|更新|输出|ACC %|AAA %|AF pp|旧组末轮 %|新组末轮 %|当前均值 %|组内 %|训练秒|",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for path in sorted(folder.glob("??????-*.json")):
        data = json.loads(path.read_text())
        seconds = sum(row["train"] for row in data["stages"])
        matrices = data["matrices"] if "matrices" in data else {"raw": data["matrix"]}
        for head, matrix in matrices.items():
            values = summary(matrix)
            lines.append(f'|{data["arm"]}|{head}|' + "|".join(f"{v:.2f}" for v in values+[seconds]) + "|")
    lines.append("")
    (folder / "tables.md").write_text("\n".join(lines))
    print("\n".join(lines[4:]))


if __name__ == "__main__":
    generate(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/"results")
