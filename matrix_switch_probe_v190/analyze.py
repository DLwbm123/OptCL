"""Keep limited prefix observations outside the main table."""
from pathlib import Path
from statistics import mean
import importlib.util
import json

here = Path(__file__).resolve().parent
out = here/"results"
prior = here.parent/"matrix_channel_path_v186"
ref = here.parent/"hundred_development_v181"
spec = importlib.util.spec_from_file_location("channel",prior/"analyze.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
from metrics import read,save,score,compare


def verify(s):
    base.validate(s,"total")
    assert all(z["local"]<=z["bound"]*1.001+1e-7 for z in s["constraints"])


def inspect(raw, changes, diag):
    for s in raw["stages"]:
        stage = s["stage"]
        if stage not in (2,10):
            assert "probes" not in s
            continue
        items = s["probes"]
        assert [z["restore"] for z in items]==["observed","buffers","vectors","backbone",
                                               "readout","last","row_scale","entry"]
        x = items[0]
        assert abs(x["old"]-s["all"][-2])<1.e-6 and abs(x["new"]-s["all"][-1])<1.e-6
        assert abs(items[-1]["old"]-raw["stages"][stage-2]["all"][-1])<1.e-6
        tag = dict(method=raw["rule"],seed=raw["job"][3],stage=stage)
        for row in items:
            assert row["n"]==500 and abs(row["raw"]-.5*(row["old"]+row["new"]))<1e-7
            assert 0<=row["auc"]<=1 and row["raw"]<=row["pair_bound"]<=1
            assert row["pair_bound"]<=.5*(row["old_outside"]+row["new_within"])+1.e-6
            assert abs(row["old"]+row["old_lost_to_new"]-row["old_outside"])<1.e-6
            changes.append(dict(**tag,restore=row["restore"],old=100*row["old"],new=100*row["new"],
                                delta_old=100*(row["old"]-x["old"]),delta_new=100*(row["new"]-x["new"]),
                                delta_both=100*(row["raw"]-x["raw"])))
        diag.append(dict(**tag,auc=x["auc"],old_margin=x["old_margin"],new_margin=x["new_margin"],
                         **{k:100*x[k] for k in ["old","new","raw","pair_bound","max_equal_gain",
                                      "old_lost_to_new","old_outside","old_given_new_mask","new_within"]}))


def analyze():
    plan, earlier, refs = [read(p/"plan.json") for p in (here,prior,ref)]
    assert plan["rules"]==["prefix","reset"]*2 and plan["audit"]==[2,10]
    assert all(plan[k]==earlier[k] for k in ("jobs","devices","radius","patches","examples","target",
                                             "source","rate","partition","heldout","ap_gain","tolerance"))
    files = [out/f"run-{i}.json" for i in range(4)]
    assert all(p.is_file() for p in files)
    rows = [read(f) for f in files]
    changes,diag,pairs,contrast,results = [],[],[],[],[]
    cells, phases, logs, stages = [],[],[],[]
    for i in (0,2):
        j = i+1
        prefix,x = rows[i:i+2]
        y = read(ref/"results"/f"run-{4+i}.json")
        z = read(ref/"results"/f"run-{5+i}.json")
        assert y["job"] == refs["jobs"][4+i] and z["rule"]=="rms"
        assert prefix["diagnostic_only"] and len(prefix["stages"])==2
        assert prefix["job"]==z["job"]==x["job"] and prefix["info"]==z["info"]==x["info"]
        assert prefix["rule"]=="prefix" and prefix["gpu"]==4 and x["rule"]=="reset"
        for p,q in zip(prefix["stages"],z["stages"][:2],strict=True):
            assert all(p[k]==q[k] for k in ("all","steps","lr","epochs"))
        inspect(prefix,changes,diag)
        inspect(x,changes,diag)
        base.diagnostic(x,cells,phases,logs,stages)
        pairs.append(((4+i,y,4),(j,x,4)))
        now = score(x,plan,j,[],3,"reset",4,"development",verify)
        results.append(now)
        for offset,method in enumerate(("total","signed")):
            old = read(prior/"results"/f"run-{i+offset}.json")
            assert old["info"]==x["info"] and old["job"]==x["job"]
            assert x["stages"][0]["all"]==old["stages"][0]["all"]
            then = score(old,earlier,i+offset,[],3,method,4,"development",lambda s:base.validate(s,method))
            contrast.append(dict(seed=now["seed"],subtract=method, **{k:now[k]-then[k] for k in
                        ("ap","old","af","learn","last","first")}))
    assert len(changes)==48 and len(diag)==6
    dec = compare(here,3,pairs,"development","reset-","reset",verify)
    checks = {}
    for rule,stage in (("prefix",2),("reset",2),("reset",10)):
        ds = [z for z in diag if z["method"]==rule and z["stage"]==stage]
        assert len(ds)==2
        ok = all(z["auc"]>=.70 and z["max_equal_gain"]>=5.-1e-8 for z in ds)
        tests = []
        for mode in ("buffers","vectors","backbone","readout","last","row_scale"):
            rs = [z for z in changes if z["method"]==rule and z["stage"]==stage and z["restore"]==mode]
            assert len(rs)==2
            if all(z["delta_old"]>=5.-1.e-8 and z["delta_new"]>=-2.5-1.e-8 for z in rs):
                tests.append(mode)
        checks[rule+str(stage)] = dict(offset=ok,interventions=tests)
    variants = [q for q in contrast if q["subtract"]=="total"]
    decision = dict(versus_fogo=dec,diagnostics=checks,
                   selection="reset" if dec["passed"] and mean(q["ap"] for q in results)>10.38+1e-8 else None,
                   reset_checks=dict(ap=all(q["ap"]>1.e-8 for q in variants),old=mean(q["old"] for q in variants)>1.e-8,
                        learn=mean(q["learn"] for q in variants)>=-2.5-1.e-8,last=mean(q["last"] for q in variants)>=-2.5-1.e-8))
    for name,table in (("switch",phases),("constraints",logs),("cells-group",cells),("stages",stages),
                       ("adjacent",diag),("interventions",changes),("vs-prior",contrast)):
        save(out,name,table)
    (out/"decision.json").write_text(json.dumps(decision,indent=2,allow_nan=False)+"\n")
    print(decision)
    print((out/"adjacent.csv").read_text())


if __name__=="__main__":
    analyze()
