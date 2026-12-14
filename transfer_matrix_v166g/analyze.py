"""Do not conflate a performance decision and a mechanism test."""
import csv
import json
from pathlib import Path
import runpy
from statistics import mean

src = Path(__file__).resolve().parent.parent/"transfer_matrix_v166e"/"analysis.py"
core = runpy.run_path(str(src))
out, cfg, write = [core[k] for k in ("out","cfg","write")]


def main():
    core["analyze"]()
    with (out/"contrasts.csv").open() as f:
        c = {r["ref"]:r for r in csv.DictReader(f) if r["arm"]==cfg["primary"]}
    with (out/"intervals.csv").open() as f:
        ci = {r["ref"]:r for r in csv.DictReader(f)
              if r["arm"]==cfg["primary"] and r["metric"]=="avg"}
    report = {}
    for ref in ["matched","static","late","no_turn"]:
        m = c[ref]
        more = float(m["avg"])>0 and 2*int(m["avg_wins"])>len(cfg["pairs"])
        report[ref] = dict(mean=float(m["avg"]),wins=int(m["avg_wins"]),
                           losses=int(m["avg_losses"]),mean_and_majority=more,
                           lower_above_zero=float(ci[ref]["low"])>0)
    (out/"mechanism.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)
    rows = []
    for order,seed in cfg["pairs"]:
        x = json.loads((out/f"pair-{order}.json").read_text())
        for name,r in x["arms"].items():
            if name in ("static","joint"):
                assert "allocation" not in r
                continue
            assert len(r["allocation"]) == 21
            for tag, entries in [("persistent",r["allocation"][:-1]),("fresh",r["allocation"][-1:])]:
                rows.append(dict(order=order,arm=name,block=tag,
                                 **{k:round(mean(v[k] for v in entries),9)
                                    for k in entries[0] if k!="index"}))
    write("allocation.csv",rows)


if __name__ == "__main__":
    main()
