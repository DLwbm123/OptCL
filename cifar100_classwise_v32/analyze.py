"""Aggregate directions within each independent seed and audit paired outcomes."""
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "cifar100_transport_v26"))
sys.path.insert(0, str(ROOT.parent / "cifar100_repair_v28"))
from metrics import interval
from report import summarize


def aggregate(folder, arm, seeds):
    summarize(folder, folder, [arm])
    summary = json.loads((folder / "summary.json").read_text())
    result = summary[f"{arm}-raw"]
    by_key = {(r["seed"], r["old"]): r for r in result["records"]}
    expected = {(s, i) for s in seeds for i in (0, 1)}
    assert len(result["records"]) == len(expected) and set(by_key) == expected
    lines = ["## 按种子配对的确认结果", "",
             "每个种子的正、反顺序先等权平均，区间以种子为统计单位。末轮与轮均均为对全部 20 类的统一预测。"
             "表中差值为候选减同起点 Adam。", "",
             "|种子|Adam 旧类 %|候选旧类 %|旧类差 pp|Adam 新类 %|候选新类 %|新类差 pp|新类轮均差 pp|",
             "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    cells = []
    for seed in seeds:
        pair = [by_key[seed, old] for old in (0, 1)]
        row = [mean(r[key][i] for r in pair) for i in (0, 1)
               for key in ("original", "current", "delta")]
        row.append(mean(r["delta"][2] for r in pair))
        cells.append(row)
        lines.append(f"|{seed}|" + "|".join(f"{v:.2f}" for v in row) + "|")
    averages = [mean(x) for x in zip(*cells)]
    lines.append("|平均|" + "|".join(f"{v:.2f}" for v in averages) + "|")
    lines += ["", "|指标|配对均值和 95% t 区间，pp|正序平均差 pp|反序平均差 pp|",
              "|---|---:|---:|---:|"]
    effects = {}
    for key, index in (("旧类末轮", 0), ("新类末轮", 1), ("新类轮均", 2), ("两任务平均", 3)):
        def difference(r):
            return r["delta"][index] if index < 3 else mean(r["delta"][:2])

        paired = [mean(difference(by_key[s, i]) for i in (0, 1)) for s in seeds]
        mu, left, right = interval(paired)
        directions = [mean(difference(by_key[s, i]) for s in seeds) for i in (0, 1)]
        effects[key] = dict(paired=paired, interval=[mu, left, right], by_order=directions)
        lines.append(f"|{key}|{mu:+.2f} [{left:+.2f}, {right:+.2f}]|{directions[0]:+.2f}|{directions[1]:+.2f}|")

    matched = [r["matched"][1]["diff"] for r in result["records"]]
    actual = [v for v in matched if v is not None]
    times = {}
    for name in ("adam", arm):
        records = [json.loads((folder / f"{s}-{i}-{name}.json").read_text()) for s, i in sorted(expected)]
        times[name] = dict(train=mean(sum(e["seconds"] for e in r["rows"]) for r in records),
                           write=mean(r["write_seconds"] for r in records),
                           memory=max(r["memory_bytes"] for r in records))
    ratio = times[arm]["train"] / times["adam"]["train"]
    passed = result["gates"]["raw_pass"]
    lines += ["", "按预设直接预测判据，本轮" + ("通过。" if passed else "未通过。"),
              "", f"等新类门槛主点可达 {len(actual)}/{len(matched)} 对。"
              f"其中旧类差为正 {sum(x > 0 for x in actual)} 对。该诊断允许双方用开发标签选择偏移。", "",
              f'第二阶段平均训练用时为 Adam {times["adam"]["train"]:.2f} 秒，候选 {times[arm]["train"]:.2f} 秒，'
              f'比值 {ratio:.2f}。两边使用同样的辅助测量，训练时长包括优化器修正和测量钩子，'
              f'不含统一评估及两边共享的 {times[arm]["write"]:.2f} 秒边界统计。'
              f'候选额外常驻算子张量为 {times[arm]["memory"]:,} 字节，临时张量及公共测量另计。']
    (folder / "paired.md").write_text("\n".join(lines) + "\n")
    (folder / "paired.json").write_text(json.dumps(dict(effects=effects, times=times, passed=passed),
                                                    allow_nan=False, indent=2, ensure_ascii=False) + "\n")
    print("\n".join(lines[-9:]))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        aggregate(ROOT / "confirmation", "live", range(316801, 316807))
    else:
        start = int(sys.argv[3])
        aggregate(Path(sys.argv[1]), sys.argv[2], range(start, start + 6))
