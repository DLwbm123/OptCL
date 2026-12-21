"""Offline readout for a single additional control. No training or dataset imports."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from analyze import check_stage, pilot_scores, write
from fixed_groups import summary, transitions
from plans import case, criteria, load, plan, prior, validate


def verify_control(full, free, config):
    assert free["job"] == full["job"] and free["rule"] == "Free"
    assert free["gpu"] == full["gpu"] == config["devices"][0]
    assert free["recipe"] == full["recipe"] and free["info"] == full["info"]
    assert free["metrics"]["cl/n_tasks_done"] == len(free["stages"]) == 5
    assert free["stages"][0]["grid"] == full["stages"][0]["grid"], "first task mismatch"
    for t, (s, ref) in enumerate(zip(free["stages"], full["stages"], strict=True)):
        check_stage(s, ref, "Free", t, config)
        assert s["rates"] == ref["rates"]
        for p in s["checks"]["parts"]:
            assert not p["observed"] and not p["registered"]
            assert p["peak"]["iterations"] <= config["settings"]["iteration_limit"]
            assert p["peak"]["objective"] <= 0
            for key in ("active_rows", "saturation", "clipped_ray", "adjusted"):
                assert p["peak"][key] == 0


def compare(full, free, previous):
    delta = {k:full[k]-free[k] for k in full}
    base = {k:free[k]-previous[k] for k in full}
    gate = criteria()
    tol = gate["history_tolerance"]
    flags = dict(ap=delta["AP"] >= gate["history_ap"]-1e-8, old=delta["old"] > 1e-8,
                 learn=delta["learn"] >= -tol-1e-8, last=delta["last"] >= -tol-1e-8)
    return dict(full_minus_free=delta, free_minus_v227_free=base, checks=flags,
                descriptive_screen=all(flags.values()), less_net_loss=delta["end_loss"] < -1e-8,
                less_final_switch_loss=delta["last_old_loss"] < -1e-8)


def table_row(row):
    return {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}


def main():
    validate()
    config = load(HERE/"plan.json")
    assert config == dict(plan("pilot"), rules=["Free"]), "only the optimizer rule may change"
    full = load(case("pilot")/"results"/"run-0.json")
    pilot_scores(full)
    runs = {"v228_Full":full, **{name:prior("ten",0,rule) for name,rule in
            [("v220_FOGO","reference"),("v224_double","double"),("v227_path","path"),
             ("v227_absolute","absolute"),("v227_free","free"),("v227_matched","matched")]}}
    out = HERE/"results"
    control = out/"run-0.json"
    paired = control.is_file()
    if paired:
        runs["v228_Free"] = load(control)
        verify_control(full, runs["v228_Free"], config)
    values, table = {}, []
    for name, run in runs.items():
        curve = transitions(run)
        values[name] = summary(run, curve)
        table.extend(dict(rule=name, seed=run["job"][3], **r) for r in curve)
    # Task 1 has no old cohort. Keep those CSV cells empty.
    fields = list(table[1])
    dest = out if paired else HERE
    write(dest,"switches",[table_row({k:r.get(k,"") for k in fields}) for r in table])
    write(dest,"summary",[table_row(dict(rule=k, **v)) for k,v in values.items()])
    if not paired:
        print("Plan checked. One new run pending. Tables use existing records only.")
        return
    report = compare(values["v228_Full"], values["v228_Free"], values["v227_free"])
    (out/"pair.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(report["checks"])


if __name__ == "__main__":
    main()
