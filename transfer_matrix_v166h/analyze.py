"""Check directional effects against the same trajectories and the simple schedule."""
import csv
import json
from pathlib import Path
import runpy
from statistics import mean

root = Path(__file__).resolve().parent.parent
lib = runpy.run_path(str(root/"transfer_matrix_v166e"/"analysis.py"))
cfg, out, write = (lib[k] for k in ("cfg","out","write"))


def main():
    pairs = lib["validate"]()
    rows = []
    for x,_ in pairs:
        prev = json.loads((root/cfg["parent"]/"results"/f"pair-{x['order']}.json").read_text())
        assert all(x[k]==prev[k] for k in ("order","seed","classes","split"))
        assert x["starts"]["0"]["score"] == prev["starts"]["0"]["score"]
        assert x["arms"]["adaptive"]["score"] == prev["arms"]["adaptive"]["score"]
        for name,v in x["arms"].items():
            if name in ("adaptive","static"):
                continue
            z = v["allocation"]
            assert len(z)==21
            for tag,data in (("persistent",z[:20]),("fresh",z[20:])):
                n = sum(t["active"] for t in data)
                vals = {k:sum(t[k] for t in data)/n if n>0 else None for k in ("before","target","after")}
                vals.update({k:mean(t[k] for t in data) for k in ("active","capped","norm_ratio","uncapped_error")})
                rows.append(dict(order=x["order"],arm=name,block=tag,**vals))
    lib["analyze"]()
    write("shares.csv",rows)
    with (out/"contrasts.csv").open() as f:
        data = {r["ref"]:r for r in csv.DictReader(f) if r["arm"] == cfg["primary"]}
    report = {}
    for ref in ("adaptive","static"):
        d = data[ref]
        report[ref] = dict(old=float(d["old"])>=-1,new=float(d["new"])>=-1,
                           avg=float(d["avg"])>0,majority=int(d["avg_wins"])>=cfg["gate"]["win"])
    decision = json.loads((out/"decision.json").read_text())
    report["eligible"] = decision["joint_decision"] and all(all(k.values()) for k in report.values())
    (out/"increment.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    main()
