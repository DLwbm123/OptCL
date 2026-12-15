from pathlib import Path
import csv
import json
import runpy

root = Path(__file__).resolve().parent.parent
out = Path("results")
cfg = json.loads(Path("lock.json").read_text())
with (out/"memory.csv").open() as f:
    banks = list(csv.DictReader(f))
assert len(banks)==len(cfg["pairs"])==24
for (order,seed),b in zip(cfg["pairs"],banks):
    x = json.loads((out/f"pair-{order}.json").read_text())
    assert order==int(b["order"]) and seed==int(b["seed"])
    assert all(b["end0_"+k]==b["load1_"+k] and 0<int(b["load1_"+k])<int(b["end1_"+k]) for k in ("body","head"))
    f1,f2 = x["external"]["fogo"]
    assert f1["rates"]==f2["rates"]==cfg["rates"]
    assert f1["state"]["centers"]==f2["loaded"]["centers"]==int(b["load1_body"])
    assert f2["state"]["centers"]==int(b["end1_body"])
    assert f1["state"]["tasks"]==[0] and f2["state"]["tasks"]==[0,1]
    assert all(s["settings"]["lr"]==cfg["adam_rate"] for s in x["external"]["adam"])
stage = runpy.run_path(str(root/"transfer_matrix_v167"/"analyze.py"))
stage["analyze"]()
with (out/"contrasts.csv").open() as f:
    contrasts = {(r["arm"],r["ref"]):r for r in csv.DictReader(f)}
def check(arm,ref):
    r = contrasts[arm,ref]
    return dict(old=float(r["old"])>=cfg["gate"]["old"],
                new=float(r["new"])>=cfg["gate"]["new"],
                average=float(r["avg"])>0,majority=int(r["old_wins"])>=cfg["gate"]["win"],
                less_forgetting=float(r["af"])<0)
outcomes = {}
for arm in cfg["verify"]:
    primary = check(arm,"fogo")
    advantage = float(contrasts[arm,"fogo"]["new"])>0
    progress = check(arm,"adaptive")
    progress.update(less_old_loss=float(contrasts[arm,"adaptive"]["old_lost"])<0,new_advantage=advantage)
    outcomes[arm] = dict(reference=primary,progress=progress,beats_new=advantage,
                         reference_pass=all(primary.values()),progress_pass=all(progress.values()))
initial = json.loads((out/"decision.json").read_text())
assert all(initial[k] == outcomes[cfg["primary"]][k] for k in ("reference_pass","progress_pass"))
(out/"assessments.json").write_text(json.dumps(outcomes,indent=2)+"\n")
print(outcomes)
runpy.run_path(str(root/"transfer_matrix_v167"/"plot.py"),run_name="__main__")
runpy.run_path(str(Path(__file__).with_name("plot_pairs.py")),run_name="__main__")
