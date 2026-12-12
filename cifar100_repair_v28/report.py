"""Compare classifier and backbone changes separately on shared held-out images."""
import json
from pathlib import Path
from statistics import mean
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "cifar100_transport_v26"))
from metrics import endpoints, gates, match


def compare(candidate, reference, head="raw", baseline_head=None):
    baseline_head = baseline_head or head
    data = json.loads(candidate.read_text())
    baseline = json.loads(reference.read_text())
    assert data["seed"] == baseline["seed"] and data["old"] == baseline["old"]
    assert len(data["rows"]) == len(baseline["rows"]) == 15
    current = endpoints(data["rows"])[head]
    original = endpoints(baseline["rows"])[baseline_head]
    with np.load(candidate.with_suffix(".npz")) as a, np.load(reference.with_suffix(".npz")) as b:
        assert np.array_equal(a["y"], b["y"]) and np.array_equal(a["ids"], b["ids"])
        y = a["y"]
        assert len(np.unique(a["ids"])) == 1000 and (np.bincount(y) == 50).all()
        scores = a[head]
        assert np.isfinite(scores).all()
        within = [int((scores[:500, :10].argmax(1) == y[:500]).sum()) / 5,
                  int((scores[500:, 10:].argmax(1) + 10 == y[500:]).sum()) / 5]
        assert [int((scores[sl].argmax(1) == y[sl]).sum()) / 5
                for sl in (slice(0, 500), slice(500, 1000))] == current[:2]
        matched = match(y, b[baseline_head], scores, endpoints(baseline["rows"])["raw"][1])
    return dict(seed=data["seed"], old=data["old"], current=current, original=original, within=within,
                delta=[round(c - o, 8) for c, o in zip(current, original)], matched=matched,
                write_seconds=data["write_seconds"], seconds=sum(row["seconds"] for row in data["rows"]),
                memory_bytes=data["memory_bytes"])


def summarize(folder, reference, arms):
    results = {}
    for arm in arms:
        paths = sorted(folder.glob(f"??????-?-{arm}.json"))
        assert paths
        for head in ("raw", "standard"):
            records = []
            for p in paths:
                stem = p.stem.rsplit("-", 1)[0]
                baseline = reference / f"{stem}-adam.json"
                if not baseline.is_file():
                    baseline = reference / f"{stem}.json"
                records.append(compare(p, baseline, head))
            results[f"{arm}-{head}"] = dict(records=records, gates=gates(records))
    (folder / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    lines = ["# 骨干更新对照", "", "各行先对两个顺序等权平均。raw 对照原始 Adam，standard 两边都用相同的标准化余量修正。"
             "等门槛按每条原始 Adam 的新类准确率定义。", "",
             "|更新与分类头|旧类末轮 %|新类末轮 %|新类轮均 %|旧类差 pp|新类差 pp|新轮均差 pp|直接预测|等门槛|",
             "|---|---:|---:|---:|---:|---:|---:|---|---|"]
    for name, result in results.items():
        g = result["gates"]
        values = [mean(r["current"][i] for r in result["records"]) for i in range(3)]
        status = ["通过" if g[k] else "未通过" for k in ("raw_pass", "matched_pass")]
        lines.append(f"|{name}|" + "|".join(f"{v:.2f}" for v in values) + "|" +
                     "|".join(f"{x[0]:+.2f}" for x in g["effect"]) + "|" + "|".join(status) + "|")
    lines += ["", "|种子|顺序|分支|旧类 %|新类 %|旧类内 %|新类内 %|等门槛旧类差 pp|训练秒数|",
              "|---:|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, result in results.items():
        for r in result["records"]:
            order = ("T1→T2", "T2→T1")[r["old"]]
            values = [*r["current"][:2], *r["within"], r["matched"][1]["diff"], r["seconds"]]
            lines.append(f'|{r["seed"]}|{order}|{name}|' +
                         "|".join(f"{v:.2f}" if v is not None else "不可达" for v in values) + "|")
    (folder / "tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:6 + len(results)]))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        summarize(ROOT / "results", ROOT.parent / "cifar100_margin_v27/results", ("preserve", "control"))
    else:
        summarize(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
