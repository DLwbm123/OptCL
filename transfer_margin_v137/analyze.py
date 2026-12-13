from pathlib import Path
import runpy
runpy.run_path(str(Path("../transfer_guard_v136/analyze.py")),run_name="__main__")

import csv
import json

def compare():
    out=Path("results")
    prev=Path("../transfer_guard_v136/results")
    target=out/"decision.json"
    d=json.loads(target.read_text())
    old=json.loads((prev/"decision.json").read_text())
    for file in out.glob("pair-??.json"):
        r=json.loads(file.read_text())
        prior=json.loads((prev/file.name).read_text())
        assert all(prior[k]==r[k] for k in ("meta","guard","original","initial"))
        for rep in r["trials"]:
            for name in ("safe","random","plain","uniform"):
                dec=rep[name]["decision"]
                assert dec["new"]<=-dec["required"]<=0.
                assert name!="plain" or dec["required"]==0.
    def get(folder):
        with (folder/"summary.csv").open() as stream:
            return next(row for row in csv.DictReader(stream)
                        if row["method"]=="safe" and row["setting"]=="all")
    first,last=get(prev),get(out)
    extra=dict(more_nonzero=d["selected"]>old["selected"],no_large_drop=not d["drops"],
               more_retention=float(last["old"])>float(first["old"])+1e-8)
    d.update(improvement=extra,advance=all(extra.values()) and d["passed"])
    target.write_text(json.dumps(d,indent=2)+"\n")
    print(extra)

compare()
