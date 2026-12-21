"""Read-only study preflight. This module never imports the trainer or reads data."""
import ast
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SETS = {
    "ten": (220, 227, (73621, 73622), 5, 71, 20),
    "hundred": (221, 226, (83101, 83102), 10, 36, 50),
}
RULES = ("Full", "Free", "Match", "H1S", "H0S", "H1L", "H0L")
MATCH_KEYS = ("source", "partition", "offset", "heldout", "train", "rate", "epochs",
              "derpp", "target", "transfer", "learning_rate", "clip")
ORDER = (
    ("A", "ten", "Full"), ("A", "hundred", "Full"),
    ("A", "ten", "Free"), ("A", "ten", "Match"),
    ("A", "hundred", "Free"), ("A", "hundred", "Match"),
    ("B", "ten", "H1S"), ("B", "hundred", "H1S"),
    ("C", "ten", "H0S"), ("C", "hundred", "H0S"),
    ("C", "ten", "H1L"), ("C", "ten", "H0L"),
    ("C", "hundred", "H1L"), ("C", "hundred", "H0L"),
)


def load(path):
    return json.loads(path.read_text())


def folder(version):
    result, = ROOT.glob(f"*_v{version}")
    return result


def case(name):
    return HERE / "cases" / name


def plan(name):
    return load(case(name)/"plan.json")


def prior(name, lane, control):
    """Single source for the existing paired rows. lane is zero-based."""
    ref, old, seeds, *_ = SETS[name]
    version, index = {
        "reference": (ref, 2*lane), "rms": (ref, 2*lane+1),
        "double": (ref+4, 2*lane+1),
        "path": (old, 4*lane), "absolute": (old, 4*lane+1),
        "free": (old, 4*lane+2), "matched": (old, 4*lane+3)
    }[control]
    data = load(folder(version)/"results"/f"run-{index}.json")
    assert data["job"][3] == seeds[lane] and data["rule"] == control
    return data


def panel_schedule():
    for wave, (part, name, rule) in enumerate(ORDER, 1):
        _, _, seeds, tasks, batches, epochs = SETS[name]
        for lane, seed in enumerate(seeds):
            yield dict(wave=wave, phase=part, dataset=name, lane=lane+1,
                       row=2*RULES.index(rule)+lane, seed=seed, rule=rule,
                       requires_row=lane if rule=="Match" else "", tasks=tasks,
                       steps_each=batches*epochs, steps=tasks*batches*epochs)


def resolve_panel(wave, lane):
    """Return a single frozen row. No clock, hardware check or launch here."""
    row, = [r for r in panel_schedule() if (r["wave"], r["lane"]) == (wave, lane)]
    name = row["dataset"]
    p = plan(name)
    idx = row["row"]
    assert p["settings"] == settings() and p["criteria"] == criteria()
    assert p["rules"][idx] == row["rule"] and p["jobs"][idx][3]==row["seed"]
    return case(name),row


def validate_panel():
    if not __debug__:
        raise RuntimeError("use a normal interpreter, with assertions enabled")
    source = ast.parse((HERE/"optimizer.py").read_text())
    actual = next(ast.literal_eval(n.value) for n in source.body if isinstance(n,ast.Assign)
                  and getattr(n.targets[0],"id",None)=="RULES")
    assert set(RULES) <= set(actual)
    with (HERE/"panel_queue.csv").open(encoding="utf-8-sig", newline="") as stream:
        saved = list(csv.DictReader(stream))
    rows = list(panel_schedule())
    assert saved == [{k:str(v) for k,v in row.items()} for row in rows]
    counts = {}
    for name,(ref, previous, seeds, tasks, batches, epochs) in SETS.items():
        p = plan(name)
        original, last = [load(folder(v)/"plan.json") for v in (ref,previous)]
        assert p["reference"] == ref and p["development_only"] and p["frozen"]
        assert not any(k in p for k in ("queue","start","deadline","started"))
        assert p["epochs"]==epochs and p["batch_size"]==128
        assert (p["tasks"],p["batches"]) == (tasks,batches)
        assert all(p[k]==cfg[k] for cfg in (original,last) for k in MATCH_KEYS if k in cfg)
        assert p["input_policy"] == last["input_policy"]
        assert p["settings"] == settings() and p["criteria"] == criteria()
        assert len(p["jobs"])==len(p["rules"])==len(p["devices"])==14
        assert p["devices"]==[4]*14  # inherited driver constraint, no allocation
        seen = set()
        for row in rows:
            if row["dataset"] != name:
                continue
            i = row["row"]
            rule = row["rule"]
            job = p["jobs"][i]
            assert job in original["jobs"] and job[-1]==1 and job[3]==row["seed"]
            assert job in last["jobs"] and rule == p["rules"][i] and i not in seen
            assert resolve_panel(row["wave"],row["lane"])==(case(name),row)
            if rule=="Match":
                src=row["requires_row"]
                assert src in seen and p["rules"][src]=="Full" and p["jobs"][src]==job
            seen.add(i)
            counts[row["phase"]] = counts.get(row["phase"],0) + row["steps"]
        assert seen==set(range(14))
        for lane in range(2):
            base = prior(name,lane,"rms")
            assert base["job"] == p["jobs"][lane] and len(base["stages"])==tasks
            for label in ("reference","double","path","absolute"):
                x = prior(name,lane,label)
                assert x["info"]==base["info"] and x["job"][:4]==base["job"][:4]
                assert len(x["stages"])==tasks
                assert all(s["steps"]==batches*epochs for s in x["stages"])
                if label!="reference":
                    assert x["recipe"]==base["recipe"]
    assert counts=={"A":150600,"B":50200,"C":150600}
    assert sum(row["tasks"] for row in rows)==210
    return dict(rows=len(rows),tasks=210,steps=sum(counts.values()),by_phase=counts,
                archived_rows=20,match_pairs=4,training_started_by_check=False)


def settings():
    return dict(width=2, probe_width=4, capacity=4, rho=.25, gamma=1., ray_rms=.0004,
                min_eigen=.001, seed=164927, seed_domain_offset=1000000007,
                seed_stage_offset=1000003, tail_threshold=20, fractions=[.0625,.25,.5],
                score_cap=8., full_floor=.95, solver_rel=.005, solver_abs=1e-8,
                iteration_limit=32, bisections=14, padding=[0.,5e-6,5e-5],
                master="float32", arithmetic="float64")


def criteria():
    return dict(external_ap=2., external_tolerance=2.5,
                history_ap=.5, history_tolerance=1., max_relative_length_error=.0001)


def schedule():
    yield dict(wave=1, phase="pilot", dataset="ten", lane=1, row=0, seed=73621,
               rule="Full", requires_row="", tasks=5, steps_each=1420, steps=7100)


def resolve(wave, lane):
    if (wave, lane) != (1, 1):
        raise ValueError("Only wave 1, lane 1 belongs to the single-run pilot")
    row, = schedule()
    p = plan("pilot")
    if (not p["pilot"] or p["reference"] != 220 or p["rules"] != ["Full"]
            or p["jobs"] != [[1, 3, 0, row["seed"], 1]] or p["devices"] != [7]
            or p["extra_diagnostics"] or p["save_length_trace"]):
        raise ValueError("The job is outside the frozen pilot")
    return case("pilot"), row


def validate():
    if not __debug__:
        raise RuntimeError("enable assertions for preflight")
    directory, row = resolve(1, 1)
    p = load(directory/"plan.json")
    with (HERE/"queue.csv").open(encoding="utf-8-sig", newline="") as stream:
        assert list(csv.DictReader(stream)) == [{k:str(v) for k,v in row.items()}]
    assert p["frozen"] and p["development_only"] and p["settings"]==settings()
    assert (p["tasks"],p["epochs"],p["batches"],p["batch_size"])==(5,20,71,128)
    assert p["epochs"]*p["batches"]*p["tasks"]==row["steps"]
    for v in (220,227):
        old = load(folder(v)/"plan.json")
        assert p["jobs"][0] in old["jobs"]
        assert all(p[k]==old[k] for k in MATCH_KEYS if k in old)
    return dict(rows=1, dataset="CIFAR-10", rule=row["rule"], seed=row["seed"],
                tasks=row["tasks"], steps=row["steps"], extra_diagnostics=False)


if __name__=="__main__":
    print(json.dumps(validate(),indent=2))
