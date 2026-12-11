"""Summarize the PyCIL-aligned run and compare it with the archived fixed-head run."""
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
def results_dir(root):
    # Published JSONs are grouped in results/; the training worker writes in place.
    archive = root / "results"
    return archive if (archive / "split.json").is_file() else root


RAW = results_dir(ROOT)
PREVIOUS = results_dir(ROOT.parent / "cifar100_ten_per_task_v22")
METHODS = {"adam": "Adam", "hard": "硬投影", "soft": "20% 谱预算"}
ORDERS = ["T1→T2", "T2→T1"]


def load(directory, filename):
    return json.loads((directory / filename).read_text())


def final_pair(directory, arm, side):
    return mean(load(directory, f"{order}-{arm}.json")["curve"][-1][side]["seen"]
                for order in range(2))


def main():
    assert load(RAW, "split.json") == load(PREVIOUS, "split.json")
    lines = [
        "# CIFAR-100 按 PyCIL finetune 对齐后的结果", "",
        "每任务新增 10 类。第二任务训练仅用新任务样本，在新 10 类上算交叉熵；"
        "两任务评估统一在已见 20 类中预测，不给任务 ID。各任务留出 500 张开发图像。"
        "保留项目的 ResNet-18、Adam、固定 BN 统计及每任务 15 轮。"
        "分类头按任务扩展，旧行复制并保留，新行按 PyCIL 初始化。"
        "方法与数据细节见[冻结协议](protocol.md)和[类别划分](results/split.json)。", "",
        "## 两任务配对续训", "",
        "每个顺序的三种方法共享切换点、分类头新增行和数据流。切换前为 10 选 1；"
        "刚扩头、末轮旧类与新类均为 20 选 1。旧类跨组率为旧类图像判为任一新类的比例。单位均为 %。", "",
        "|顺序|方法|切换前|刚扩头|末轮旧类|末轮新类|末轮均值|新类 15 轮均值|末轮旧类 10 选 1|旧类跨组率|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    curves = {}
    for order, name in enumerate(ORDERS):
        reference = load(RAW, f"{order}-adam.json")
        for arm, label in METHODS.items():
            result = load(RAW, f"{order}-{arm}.json")
            assert result["old_head_unchanged"]
            assert all(result[k] == reference[k] for k in ("switch", "fixed20"))
            curve = result["curve"]
            assert len(curve) == 15
            assert all(e["steps"] == 36 and e["old"]["n"] == e["new"]["n"] == 500 for e in curve)
            old, new = curve[-1]["old"], curve[-1]["new"]
            auc = mean(e["new"]["seen"] for e in curve)
            curves[order, arm] = (old["seen"], new["seen"], auc)
            values = (result["switch"]["seen"], result["fixed20"]["seen"], old["seen"], new["seen"],
                      (old["seen"] + new["seen"]) / 2, auc, old["task"], old["cross"])
            lines.append(f"|{name}|{label}|" + "|".join(f"{v:.2f}" for v in values) + "|")

    adam_pairs = [load(RAW, f"{order}-adam.json") for order in range(2)]
    pre = mean(r["switch"]["seen"] for r in adam_pairs)
    expanded = mean(r["fixed20"]["seen"] for r in adam_pairs)
    retained = mean(r["curve"][-1]["old"]["seen"] for r in adam_pairs)
    lines += ["", f"Adam 两个顺序平均，旧类从切换前的 {pre:.2f}% 到刚扩头的 {expanded:.2f}%，"
              f"再到训练第二任务后的 {retained:.2f}%。在相同 20 类候选下，第二阶段训练对应"
              f" {expanded - retained:.2f} pp 的旧类准确率下降。"]

    lines.extend(["", "## 双顺序平均与开发门槛", "",
                  "门槛要求旧类最终相对 Adam 均值至少 +2 pp 且两个顺序均提高，"
                  "新类末轮与 15 轮均值的双顺序差均不低于 −1 pp。", "",
                  "|相对同协议 Adam|旧类最终差 pp|新类最终差 pp|新类轮均差 pp|门槛|",
                  "|---|---:|---:|---:|---|"])
    for arm in ("hard", "soft"):
        changes = [tuple(v - a for v, a in zip(curves[i, arm], curves[i, "adam"])) for i in range(2)]
        old, new, auc = map(mean, zip(*changes))
        passed = old >= 2 and all(x[0] > 0 for x in changes) and min(new, auc) >= -1
        lines.append(f'|{METHODS[arm]}|{old:+.2f}|{new:+.2f}|{auc:+.2f}|{"通过" if passed else "未通过"}|')

    lines.extend(["", "以相同开发划分和类别排列对照旧协议。旧协议从第一步起在固定 100 行上算交叉熵；"
                  "两个协议在第二阶段结束时都在同一组 20 类上评估。分类头初始化、扩展方式及训练损失一同改变。", "",
                  "|方法|旧协议旧类 %|本轮旧类 %|旧协议新类 %|本轮新类 %|", "|---|---:|---:|---:|---:|"])
    for arm, label in METHODS.items():
        values = [final_pair(d, arm, side) for side in ("old", "new") for d in (PREVIOUS, RAW)]
        lines.append(f"|{label}|" + "|".join(f"{v:.2f}" for v in values) + "|")

    activity = []
    for order, name in enumerate(ORDERS):
        curve = load(RAW, f"{order}-soft.json")["curve"]
        active = sum(e["active"] for e in curve)
        steps = sum(e["steps"] for e in curve)
        activity.append(f"{name} 为 {active}/{steps} 步")
    lines += ["", "20% 谱预算实际触发修正的次数，" + "，".join(activity) + "。"]

    first = load(RAW, "0-adam.json")
    matrix = [[first["switch"]], [first["curve"][-1][s] for s in ("old", "new")],
              *load(RAW, "continuation.json")]
    assert [len(row) for row in matrix] == list(range(1, 11))
    assert all(cell["n"] == 500 and 0 <= cell["seen"] <= cell["task"] <= 100
               for row in matrix for cell in row)
    lines += ["", "## 正序 Adam 完整十任务", "",
              "各行按当时已见的全部类别统一评估。最后一行是 100 选 1，单位 %。", "",
              "|已学任务数|已见任务均值|" + "|".join(f"T{i}" for i in range(1, 11)) + "|",
              "|---:|---:|" + "---:|" * 10]
    for stage, row in enumerate(matrix, 1):
        seen = [v["seen"] for v in row]
        cells = [f"{v:.2f}" for v in seen] + ["—"] * (10 - stage)
        lines.append(f"|{stage}|{mean(seen):.2f}|" + "|".join(cells) + "|")
    forgetting = mean(max(row[i]["seen"] for row in matrix[i:]) - matrix[-1][i]["seen"] for i in range(9))
    masked = mean(r["task"] for r in matrix[-1])
    previous = mean(r["seen"] for r in load(PREVIOUS, "continuation.json")[-1])
    lines += ["", f"十任务 Adam 最终平均 {mean(seen):.2f}%，旧协议为 {previous:.2f}%。"
              f"前九个任务各自历史最高到最终的平均跌幅为 {forgetting:.2f} pp。"
              f"同一模型给定任务 ID、仅在对应十类中选时平均 {masked:.2f}%。", "",
              "一个训练种子、一个类别排列。两任务结果覆盖前两组的正反顺序，十任务结果只覆盖正序 Adam。"
              "以上均为开发集结果。原始逐轮数据见 [results](results/)。"]
    (ROOT / "report_zh.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
