"""Separate utility of the update from the necessity of its directional memory."""
import csv
import json
from pathlib import Path
import runpy
from statistics import mean

source = Path(__file__).resolve().parent.parent/"transfer_matrix_v166e"/"analysis.py"
lib = runpy.run_path(str(source))
out, cfg, write = (lib[k] for k in ("out","cfg","write"))


def main():
    lib["analyze"]()
    rows = []
    for order,_ in cfg["pairs"]:
        x = json.loads((out/f"pair-{order}.json").read_text())
        for name,v in x["arms"].items():
            stats = v["allocation"]
            assert [s["index"] for s in stats] == list(range(21))
            for region, data in [("persistent",stats[:20]),("fresh",stats[20:])]:
                rows.append(dict(order=order,arm=name,block=region,
                                 **{k:round(mean(z[k] for z in data),9)
                                    for k in stats[0] if k!="index"}))
    write("allocation.csv",rows)
    with (out/"contrasts.csv").open() as f:
        c = {r["ref"]:r for r in csv.DictReader(f) if r["arm"]==cfg["primary"]}
    report = {}
    for ref in ["half","random","matched","late","no_turn"]:
        if ref not in c:
            continue
        s = c[ref]
        report[ref] = dict(avg=float(s["avg"]),wins=int(s["avg_wins"]),losses=int(s["avg_losses"]),
                           positive_mean=float(s["avg"])>0,majority=2*int(s["avg_wins"])>len(cfg["pairs"]))
    if "matched" in report:
        m = report["matched"]
        report["adaptive_over_matched"] = m["majority"] and m["positive_mean"]
    (out/"mechanism.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    main()
