"""Read one pilot result against existing same-seed controls. Panel code is dormant."""
from collections import defaultdict
import json
from statistics import mean, median
import sys

if __package__:
    from .plans import ROOT, RULES, SETS, case, load, plan, prior, validate, validate_panel
else:
    from plans import ROOT, RULES, SETS, case, load, plan, prior, validate, validate_panel

sys.path.insert(0, str(ROOT))
from matrix_output_span_v222.evaluation import rows, terminal, write

ARCHIVE = ("reference", "double", "path", "absolute")
CONTRASTS = [("Full", v) for v in (*ARCHIVE, "Free", "Match", "H1S")] + [
    ("H1S","H0S"), ("H1L","H0L"), ("H1S","H1L"), ("H0S","H0L"), ("Free","double")]


def metrics(entry):
    z = terminal(entry)
    stages = entry["stages"]
    z["old_start"] = 100*mean(s["all"][-1] for s in stages[:-1])
    z["drop1"] = z["old_start"] - z["next"]
    z["second"] = 100*stages[1]["all"][1]
    z["worst_old"] = 100*min(stages[-1]["all"][:-1])
    z["area"] = 100*mean(mean(s["all"]) for s in stages)
    n = len(stages)
    assert abs(z["AP"]-((n-1)*z["old"]+z["last"])/n)<1e-7
    return z


def diffs(values):
    subtract = lambda a,b: {k:a[k]-b[k] for k in a}
    result = {a+"-"+b:subtract(values[a], values[b]) for a,b in CONTRASTS}
    result["interaction"] = subtract(result["H1S-H0S"],result["H1L-H0L"])
    return result


def decision(p, paired):
    c = p["criteria"]
    def assess(name, external):
        two = [r[name] for r in paired]
        assert len(two)==2
        avg = {k:mean(q[k] for q in two) for k in two[0]}
        tolerance = c["external_tolerance" if external else "history_tolerance"]
        gain = c["external_ap" if external else "history_ap"]
        checks = dict(both_ap=all(q["AP"]>0 for q in two),both_old=all(q["old"]>0 for q in two),
                      gain=avg["AP"]>=gain-1e-8, learn=avg["learn"]>=-tolerance-1e-8,
                      last=avg["last"]>=-tolerance-1e-8)
        if external:
            checks["af"] = avg["AF"] < 0
        return dict(passed=all(checks.values()), reasons=checks)
    screens = {k:assess("Full-"+k,k=="reference") for k in ("reference","Free","Match")}
    return dict(external=screens["reference"]["passed"],
                history=screens["Free"]["passed"] and screens["Match"]["passed"],
                above_double=all(r["Full-double"]["AP"]>0 for r in paired), checks=screens)


def check_stage(s,r,rule,t,p):
    count = p["epochs"]*p["batches"]
    assert s["stage"]==r["stage"]==t+1 and s["lr"]==r["lr"]
    assert s["epochs"]==p["epochs"] and s["steps"]==r["steps"]==count
    if p["reference"]==220:
        assert s["draws"]==r["draws"]==1420*t and s["stored_groups"]==r["stored_groups"]
    a = s["checks"]
    assert a["steps"]==count and a["rule"]==rule and a["stage"]==t
    assert s["external_scalar_control"]==(rule=="Match" and t>0)
    assert a["blocks"]==len(a["parts"])==22
    assert a["mean"]["uphill"]==0 and s["optimizer_history"]==a["history_bytes"]
    for item in a["parts"]:
        if rule in ("Free","Match"):
            assert not item["kept"] and not a["history_bytes"]
        else:
            assert item["observed"] and len(item["kept"])<=4
            assert all(0<=k<=t for k in item["kept"])
        m = item["peak"]
        assert m["saturation"]<=1 and m["relative_length"]<=1+1e-12
        if rule=="Match":
            assert m["length_error"]<=p["criteria"]["max_relative_length_error"]
        else:
            assert m["length_error"]==0.
        if rule not in ("H0L","H1L","Match") or (rule=="Match" and t==0):
            assert item["mean"]["certified"]==1.
    if p.get("pilot"):
        assert not s["external_scalar_control"] and "diagnostics" not in s
        return
    d = s["diagnostics"]
    assert len(d["positive_floor_multiplier"])==22
    assert len(d["curve"])==(10 if t else 5)
    assert len(d["sensitivity"])==(6 if rule=="Full" and t+1<p["tasks"] else 0)
    assert len(d["solver"])==(count//128+2 if rule=="Full" else 0)


def details(tables, s, key):
    d = s["diagnostics"]
    parts = s["checks"]["parts"]
    for j,part in enumerate(parts):
        e = part.get("energy",[""]*3)
        tables["blocks"].append(dict(**key,block=j, e1=e[0],e2=e[1],e3=e[2],
            eligible=part["registered"],kept=" ".join(str(i+1) for i in part["kept"]),
            c=part.get("confidence",""),log_e=part.get("log_e",""),radius=part.get("radius",""),
            floor_rate=d["positive_floor_multiplier"][j]/s["steps"],
            peak_bound=part["peak"]["bound"],max_length_error=part["peak"]["length_error"],
            **part["mean"]))
    for step,j,loss,joint,within,margin in d["curve"]:
        tables["curve"].append(dict(**key,step=step,group=j+1,loss=loss,
            joint=100*joint,within=100*within,gap=100*(within-joint),margin=margin))
    for rec in d["solver"]:
        for v in rec["values"]:
            ref = v["tight"]
            for label in ("L","Once","S"):
                x = v[label]
                valid = x is not None and ref is not None
                diff = x[0]-ref[0] if valid else None
                tables["solver"].append(dict(**key,step=rec["step"],block=v["block"],mode=label,
                    comparable=valid,lower=max(0.,diff) if valid else "",
                    upper=diff+ref[1] if valid else "", bound=x[1] if x else "",
                    meets_bound=x[1]<=1e-8+.005*max(0.,-x[0]) if x else "",
                    work=x[2] if x else "",p=v["floor"]))
    for probe in d["sensitivity"]:
        j = probe["block"]
        observed = parts[j]["registered"]
        for amp in (.0001,.0004):
            items = defaultdict(dict)
            for label,rms,sign,*v in probe["perturbations"]:
                if rms==amp:
                    items[label][sign] = v
            if items:
                assert len([a for a in items if a.startswith("random")])==10
            inc = {k:.5*(v[-1][0]+v[1][0])-d["baseline"][0] for k,v in items.items()}
            midpoint = median(v for k,v in inc.items() if k.startswith("random")) if inc else None
            tables["sensitivity"].append(dict(**key,block=j,parameter=probe["parameter"],
                 registered=observed,rms=amp,first_energy=probe["tail_first"],
                 new_energy=probe["tail_new"],increase=inc.get("candidate",""),
                 first=inc.get("first",""),left=inc.get("left",""),right=inc.get("right",""),
                 random_median=midpoint,excess=inc["candidate"]-midpoint if inc else ""))


def collect(name):
    p = plan(name)
    tables = defaultdict(list)
    paired = []
    for lane,seed in enumerate(SETS[name][2]):
        base = prior(name,lane,"rms")
        group = {label:prior(name,lane,label) for label in ARCHIVE}
        for i,rule in enumerate(p["rules"]):
            if p["jobs"][i][3]!=seed:
                continue
            row = load(case(name)/"results"/f"run-{i}.json")
            assert row["job"]==p["jobs"][i] and row["rule"]==rule
            assert row["gpu"]==p["devices"][i]
            assert row["info"]==base["info"] and row["recipe"]==base["recipe"]
            assert row["metrics"]["cl/n_tasks_done"]==len(row["stages"])==p["tasks"]
            for t,(stage,old) in enumerate(zip(row["stages"],base["stages"],strict=True)):
                check_stage(stage,old,rule,t,p)
                details(tables,stage,dict(rule=rule,seed=seed,task=t+1))
            group[rule] = row
        for first,*rest in (("Full","Free","Match"),("H1S","H0S"),("H1L","H0L")):
            assert all(group[k]["stages"][0]["grid"]==group[first]["stages"][0]["grid"] for k in rest)
        values = {}
        for rule,entry in group.items():
            values[rule] = metrics(entry)
            _,cells,course = rows(entry,"new" if rule in RULES else "archive","")
            tables["matrix"].extend(cells)
            tables["stages"].extend(course)
            tables["runs"].append(dict(rule=rule, seed=seed, **values[rule], seconds=entry["elapsed"],
                                       peak=max(s["peak"] for s in entry["stages"])))
        paired.append(diffs(values))
        for k,v in paired[-1].items():
            tables["pairs"].append(dict(contrast=k,seed=seed,**v))
    for k in paired[0]:
        avg = {field:mean(r[k][field] for r in paired) for field in paired[0][k]}
        tables["summary"].append(dict(contrast=k,**avg))
    return tables,decision(p,paired)


def analyze_panel():
    validate_panel()
    missing = [(name,i) for name in SETS for i in range(14)
               if not (case(name)/"results"/f"run-{i}.json").is_file()]
    if missing:
        raise SystemExit(f"Incomplete paired panel ({len(missing)} missing). No scores written.")
    data = {name:collect(name) for name in SETS}
    for name,(tables,decision_data) in data.items():
        out = case(name)/"results"
        for key,table in tables.items():
            write(out,key,table)
        (out/"decision.json").write_text(json.dumps(decision_data,indent=2,allow_nan=False)+"\n")
        print(name,decision_data)


def pilot_scores(result):
    p = plan("pilot")
    base = prior("ten",0,"rms")
    assert result["job"]==p["jobs"][0] and result["rule"]=="Full"
    assert result["gpu"]==p["devices"][0]
    assert result["info"]==base["info"] and result["recipe"]==base["recipe"]
    assert result["metrics"]["cl/n_tasks_done"]==len(result["stages"])==5
    for t,(stage,old) in enumerate(zip(result["stages"],base["stages"],strict=True)):
        check_stage(stage,old,"Full",t,p)
    values = {"Full":metrics(result)}
    for label in ("reference","double","path","absolute","free","matched"):
        old = prior("ten",0,label)
        assert old["info"]==result["info"] and old["job"][:4]==result["job"][:4]
        assert old["recipe"]==result["recipe"]
        values[label] = metrics(old)
    return values


def pilot_audit(stage):
    """Recover totals from the per-block averages, without a second training pass."""
    checks = stage["checks"]
    parts = checks["parts"]
    steps = stage["steps"]

    def count(key):
        n = sum(part["mean"][key]*steps for part in parts)
        assert abs(n-round(n)) < 1e-6
        return round(n)

    def peak(key):
        return max(part["peak"][key] for part in parts)

    assert peak("objective") <= 0 and peak("iterations") <= plan("pilot")["settings"]["iteration_limit"]
    return dict(task=stage["stage"], steps=steps, blocks=len(parts), updates=steps*len(parts),
                certified=count("certified"), tail_pass=sum(p["tail_pass"] for p in parts),
                registered=sum(p["registered"] for p in parts), kept=sum(len(p["kept"]) for p in parts),
                min_log_e=min(p["log_e"] for p in parts), clipped_ray=count("clipped_ray"),
                active_rows=count("active_rows"), adjusted=count("adjusted"), blocked=count("blocked"),
                max_padding=peak("padding"), max_floor_multiplier=peak("floor_multiplier"),
                max_saturation=peak("saturation"), max_relative_length=peak("relative_length"),
                mean_iterations=mean(p["mean"]["iterations"] for p in parts),
                max_iterations=peak("iterations"), max_bound=peak("bound"),
                history_bytes=checks["history_bytes"], cache_bytes=checks["cache_bytes"],
                peak_allocated=stage["peak"], seconds=stage["secs"])


def pilot_transition(rule, run):
    """Use the same old groups on both sides of the last task boundary."""
    before, after = run["stages"][-2:]
    for j, (a, b, grid) in enumerate(zip(before["all"], after["all"][:-1],
                                         after["grid"][:-1], strict=True)):
        assert abs(b-grid["hits"]/grid["n"]) < 1e-7
        yield dict(rule=rule, group=j+1, before=100*a, after=100*b, loss=100*(a-b),
                   within=100*grid["within"]/grid["n"], to_last=100*grid["current"]/grid["n"])


def main():
    pilot = validate()
    out = case("pilot")/"results"
    if not (out/"run-0.json").is_file():
        raise SystemExit("Pilot not complete. No scores written.")
    result = load(out/"run-0.json")
    values = pilot_scores(result)
    _,cells,stages = rows(result,"pilot","")
    write(out,"matrix",cells)
    write(out,"stages",stages)
    write(out,"audit",[pilot_audit(s) for s in result["stages"]])
    write(out,"transition",[item for k in values for item in pilot_transition(
        k, result if k=="Full" else prior("ten",0,k))])
    write(out,"runs",[dict(rule=k,seed=pilot["seed"],source="pilot" if k=="Full" else "archive",**v)
                      for k,v in values.items()])
    write(out,"pairs",[dict(contrast="Full-"+k,seed=pilot["seed"],
                            **{a:values["Full"][a]-v[a] for a in v})
                       for k,v in values.items() if k!="Full"])
    print(pilot,values["Full"])


if __name__=="__main__":
    main()
