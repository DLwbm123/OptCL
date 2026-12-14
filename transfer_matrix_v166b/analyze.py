"""Make AF branch-specific and keep the offline diagnostic outside the gates."""
import sys
from pathlib import Path
import runpy
import csv
import json

source = Path(__file__).resolve().parent.parent/"transfer_matrix_v166"/"analyze.py"
lib = runpy.run_path(str(source))
write, cfg, out = (lib[k] for k in ("write","cfg","out"))


def main():
    lib["main"]()
    details, triggers = [], []
    for order, seed in cfg["pairs"]:
        x = json.loads((out/f"pair-{order}.json").read_text())
        stages = {"first": x["first_modes"]}
        for arm, rec in x["arms"].items():
            assert rec["initial"] == ("mode" if arm in ("null","first_only") else "base")
            if "modes" in rec:
                stages[arm] = rec["modes"]
            o,n = rec["score"]
            cf = rec["counterfactual"]
            details.append(dict(order=order,arm=arm,old=o["seen"],new=n["seen"],
                                **cf,centered_avg=(cf["centered_old"]+cf["centered_new"])/2))
        for phase, z in stages.items():
            assert sum(r["count"] for r in z["blocks"]) == 21
            triggers.append(dict(order=order,phase=phase,count=z["active"],
                                 blocks=" ".join(str(r["index"]) for r in z["blocks"] if r["active"]),
                                 persistent=sum(r["active"] for r in z["blocks"][:-1]),
                                 fresh=z["blocks"][-1]["active"],error=z["max_progress_error"],
                                 old_action=z["max_old_action"],max_step_ratio=z["max_step_ratio"],
                                 bytes=z["extra_bytes"]))
    write("counterfactual.csv",details)
    write("triggers.csv",triggers)


if __name__ == "__main__":
    main()
