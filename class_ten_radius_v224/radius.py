"""An optimizer-only bracket, paired against both fixed rows."""
from pathlib import Path
import sys
root = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root/"matrix_output_span_v222"))
from evaluation import study,load,screen,write
refs = {220:"class_replay_pair_v220",221:"class_transfer_pair_v221"}


def check(stage,name,seed,rows):
    a = stage["checks"]
    assert stage["rms"]=={"half":.0001,"double":.0004}[name]
    assert stage["optimizer_history"]==0 and a["mean"]["uphill"]==0
    assert a["mean"]["gradient_work"]>0. and a["blocks"]==22
    ratio = a["peak"]["norm"]/stage["nominal_norm"]
    assert abs(ratio-1.)<1.e-3
    rows.append(dict(rule=name, seed=seed, task=stage["stage"], rms=stage["rms"],
                     peak_ratio=ratio, mean_norm=a["mean"]["norm"], cosine=a["mean"]["gradient_cos"]))


def assess(summary,pairs,p):
    table = {}
    for name in ("half","double"):
        x = screen(summary,pairs,p,name)
        x["higher_both_than_anchor"] = x["checks"]["native"]
        x["better_acquisition"] = summary[name+"_minus_rms"]["learn"]>=1
        table[name] = x
    return dict(comparisons=table,passed=[n for n in table if table[n]["passed"]],
                selection=None,usage="amplitude diagnosis")


def analyze(folder):
    plan = load(folder/"plan.json")
    prior = root/refs[plan["reference"]]
    return study(folder,prior,["half","double"],check,assess,False)
