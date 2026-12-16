"""Only complete, matched, predeclared records enter the final comparison."""
import importlib.util
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
previous = here.parent/"matrix_signed_response_v185"
ref = here.parent/"visual_benchmark_v170"
sys.path.insert(0,str(previous))
spec = importlib.util.spec_from_file_location("locked", previous/"analyze.py")
locked = importlib.util.module_from_spec(spec)
spec.loader.exec_module(locked)
sys.path.insert(0,str(here.parent/"cifar_transfer_v180"))
from metrics import read, compare
from plot import draw


def verify(s):
    locked.verify(s,"reset")


def analyze():
    plan = read(here/"plan.json")
    arm = "reset"
    b = 2
    prior = read(ref/("plan.json" if b == 2 else "supplement.json"))
    expected = [4,60,62,64] if b == 2 else [66,68,70,72,74]
    assert plan["baseline"] == expected and plan["source"] == prior["source"]
    assert plan["rules"] == [arm]*len(expected) and plan["min_wins"] == len(expected)-1
    assert read(previous/"results"/"decision.json")["selection"] == arm
    pairs = []
    for j,i in enumerate(expected):
        r = read(ref/"results"/f"run-{i}.json")
        k = i-prior.get("start_id",0)
        assert r["job"] == prior["jobs"][k] and r["gpu"] == prior["devices"][k]
        x = read(here/"results"/f"run-{j}.json")
        pairs.append(((i,r,r["gpu"]), (j,x,plan["devices"][j])))
    decision = compare(here,b,pairs,"formal","",arm,verify)
    draw(here/"results","CIFAR-100   任务增量   ·   AlexNet，无回放","任务内位移")
    return decision


if __name__ == "__main__":
    analyze()
