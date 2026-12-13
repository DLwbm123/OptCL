"""Audit the numerical check repair. No attempt is added to the paired sample count."""
import csv
import json
from pathlib import Path


def audit(first, corrected):
    assert first.resolve()!=corrected.resolve(), "Pass distinct initial and corrected result directories"
    runs = []
    for i in range(1,10):
        name = f"pair-{i:02d}.json"
        a,b = (json.loads((folder/name).read_text()) for folder in (first,corrected))
        assert all(a[k]==b[k] for k in ("i","kind","order","seed","steps","split","initial"))
        p,q = a["plan"],b["plan"]
        counts = 0
        for arm in b["arms"]:
            counts += int(all(a["arms"][arm][panel][key]==b["arms"][arm][panel][key]
                for key in ("correct","within","restricted","lost","won")
                for panel in ("old","new","check","risk")))
        same_choice = sum((p[k]["selected"],p[k]["stop"])==(q[k]["selected"],q[k]["stop"])
                          for k in ("mean","margin","joint"))
        records = [q[k] for k in ("guard2","guard3")]+[
            it["solver"] for k in ("mean","margin","joint") for it in q[k]["path"] if it["solver"]]
        runs.append(dict(i=i,kind=a["kind"],order=a["order"],scores_equal=counts,
                    selection_equal=same_choice,initial_validity_equal=all(
                        p[k]["valid"]==q[k]["valid"] for k in ("guard2","guard3")),
                    action_metrics_equal=sum(p["actions"][arm]==q["actions"][arm] for arm in b["arms"]),
                    n_projections=len(records),max_solver_error=max(r["solver_error"] for r in records),
                    max_write_error=max(r["error"] for r in records)))
    with (corrected/"repeat.csv").open("w",newline="") as fp:
        writer = csv.DictWriter(fp,fieldnames=list(runs[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(runs)


if __name__=="__main__":
    audit(Path("../transfer_boundary_v151/results"), Path("results"))
