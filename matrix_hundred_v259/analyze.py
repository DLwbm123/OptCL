"""Audit matched development runs and report all-task and old-task quantities."""
from pathlib import Path
import sys
import math

here = Path(__file__).resolve().parent
root = here.parent
sys.path.insert(0,str(root))
from matrix_trajectory_v228.plans import load,prior
from matrix_stream_v229.analyze import write
from matrix_split_v230.geometry import readout
from matrix_output_span_v222.evaluation import rows,terminal
from matrix_hundred_v259.study import validate


def report(directory):
    p = validate(directory)
    out = directory/"results"
    scores,contrasts,cells,checks,events,counts,curves = [],[],[],[],[],[],[]
    for i,job in enumerate(p["jobs"]):
        r = load(out/f"run-{i}.json")
        assert r["job"]==job and r["gpu"]==7 and r["version"]==p["version"]
        assert r["rule"]==p["rules"][i] and r["parameters"]==p["parameters"][i]
        seed = job[3]
        lane = int(seed==83102)
        refs = {k:prior("hundred",lane,k) for k in ("reference","rms","double","free","matched","path")}
        base = refs["rms"]
        assert r["recipe"]==base["recipe"] and r["recipe"]["derpp"]==p["derpp"]
        assert r["info"]==base["info"] and len(r["stages"])==r["metrics"]["cl/n_tasks_done"]==10
        assert all(len(g)==10 for g in r["info"]["sequence"])
        assert sorted(sum(r["info"]["sequence"],[]))==list(range(100))
        tag = dict(row=i,seed=seed,rule=r["rule"])
        for j,(s,b) in enumerate(zip(r["stages"],base["stages"],strict=True),1):
            assert s["stage"]==j and s["epochs"]==50 and s["steps"]==s["selected_step"]==1800
            assert s["lr"]==b["lr"] and s["rates"]==b["rates"] and not s["private_restore"]
            assert len(s["grid"])==j
            for a,g in enumerate(s["grid"],1):
                assert g["n"]==500 and g["task"]==a and g["hits"]+g["cross"]==g["within"]
                assert len(g["predicted"])==10 and sum(g["predicted"])==500
                assert sum(g["lost_to"])==g["cross"] and g["lost_to"][a-1]==0
                assert abs(g["hits"]/g["n"]-s["all"][a-1])<1.e-7
            c = s["checks"]
            assert c["steps"]==c["min_steps"]==1800 and c["blocks"]==22
            assert c["totals"]["count"]==39600 and all(math.isfinite(v) for v in c["totals"].values())
            assert s["optimizer_history"]==c["history_bytes"]
            checks.append(dict(**tag,task=j,history_bytes=s["optimizer_history"],**c["totals"]))
            for line in c.get("dual",[]):
                assert j==1 and all(math.isfinite(x) for x in line)
                events.append(dict(**tag,task=j,**dict(zip(c["dual_columns"],line,strict=True))))
        a = terminal(r)
        assert math.isclose(10*a["AP"],9*a["old"]+a["last"],abs_tol=1.e-6)
        assert math.isclose(a["within"]-a["cross"],a["old"],abs_tol=1.e-6)
        assert math.isclose(a["old"]+a["end_loss"],(10*a["learn"]-a["last"])/9,abs_tol=1.e-6)
        final = r["stages"][-1]["grid"]
        hits = sum(g["hits"] for g in final)
        full = round(50*a["full"])
        assert abs(50*a["AP"]-hits)<1.e-4 and abs(full-50*a["full"])<1.e-3
        counts.append(dict(**tag,grouped=hits,separate_full=full,difference=hits-full))
        scores.append(dict(**tag,**a,seconds=r["elapsed"],peak=max(x["peak"] for x in r["stages"]),
                           history=max(x["optimizer_history"] for x in r["stages"])))
        _,grid,curve = rows(r,"development","")
        cells.extend(grid)
        curves.extend(curve)
        if seed in (83101,83102):
            for name,q in refs.items():
                assert q["info"]==r["info"] and q["job"][3]==seed
                assert q["recipe"]["derpp"]==r["recipe"]["derpp"] and q["recipe"]["clip"]==r["recipe"]["clip"]
                b = terminal(q)
                contrasts.append(dict(**tag,against=name,**{k:a[k]-b[k] for k in a}))
        print(tag, {k:round(v,4) for k,v in a.items()}, "grouped/full",hits,full)
    for name,values in (("scores",scores),("contrasts",contrasts),("cells",cells),
                        ("checks",checks),("dual",events),("curves",curves),("counts",counts)):
        if values:
            write(out,name,values)
    readout(directory)


if __name__=="__main__":
    report(here)
