from pathlib import Path
import csv,json
import runpy

root = Path(__file__).resolve().parent.parent
analysis = runpy.run_path(str(root/"transfer_matrix_v167"/"analyze.py"))
records = analysis["match"]()
rows = []
for x,_,_ in records:
    for tag,arm in (("b","oblique"),("d","consensus")):
        prev = json.loads((root/("transfer_matrix_v167"+tag)/"results"/f"pair-{x['order']}.json").read_text())
        assert all(x[k]==prev[k] for k in ("seed","order","split","classes"))
        for k in ("score","competition","audit_pair"):
            assert x["arms"][arm][k] == prev["arms"][arm][k]
    for name,a in x["arms"].items():
        rows.append(dict(order=x["order"],seed=x["seed"],arm=name,**a["counterfactual"]))
analysis["analyze"]()
with Path("results/counterfactual.csv").open("w",newline="") as f:
    w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
runpy.run_path(str(root/"transfer_matrix_v167"/"plot.py"),run_name="__main__")
