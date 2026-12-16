"""Analyze fixed-matrix-rule contrasts and an interaction on development streams."""
from pathlib import Path
import importlib.util
from statistics import mean
import json

here=Path(__file__).resolve().parent
out=here/"results"
prev=here.parent/"matrix_switch_probe_v190"
spec=importlib.util.spec_from_file_location("audit",prev/"analyze.py")
audit=importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
from metrics import read,save,score,compare


def verify(s,arm):
    audit.base.validate(s,"total")
    if arm=="linked":
        audit.verify(s)
    if s["stage"]==1:
        assert "scale" not in s
        return
    v=s["scale"]
    assert 0<=v["min"]<=v["fraction"]+1.e-8<=v["max"]+2.e-8<=1.00001
    assert abs(v["actual"]-s["checks"]["mean"]["norm"])<1.e-7
    assert v["roundoff"]<1.e-5 and v["work"]>=-1.e-10
    assert v["vector_after"]<=v["vector_before"]+1.e-5


def analyze():
    plan=read(here/"plan.json")
    assert plan["rules"]==["linked","soft"]*2 and plan["previous"]==["reset","total"]*2
    original=read(prev/"plan.json")
    assert all(original[k]==plan[k] for k in ("jobs","devices","radius","patches","examples","target",
                                            "source","rate","partition","heldout","ap_gain","tolerance","audit"))
    runs=[read(out/f"run-{i}.json") for i in range(4)]
    changes,diag,cells,phases,logs,stages,scales,contrast=[],[],[],[],[],[],[],[]
    winner,tests,means=[],{},{}
    for j,(name,old,where) in enumerate([("linked","reset",prev),("soft","total",audit.prior)]):
        pairs=[]
        for i in (0,2):
            g=read(audit.ref/"results"/f"run-{i+4}.json")
            oldrun=read(where/"results"/f"run-{i+1-j}.json")
            x=runs[i+j]
            assert x["rule"]==name and x["matrix"]==oldrun["rule"]==old
            assert x["info"]==oldrun["info"]==g["info"] and x["job"]==oldrun["job"]
            assert x["stages"][0]["all"]==oldrun["stages"][0]["all"]
            assert x["gpu"]==oldrun["gpu"]==g["gpu"]==4
            now=score(x,plan,i+j,[],3,name,4,"development",lambda s:verify(s,name))
            before=score(oldrun,original,i+1-j,[],3,old,4,"development",
                         audit.verify if old=="reset" else lambda s:audit.base.validate(s,"total"))
            contrast.append(dict(seed=x["job"][3],method=name,subtract=old,**{k:now[k]-before[k]
                for k in ["ap","old","af","learn","last","first"]}))
            audit.inspect(x,changes,diag)
            audit.base.diagnostic(x,cells,phases,logs,stages)
            for s in x["stages"][1:]:
                scales.append(dict(method=name,seed=x["job"][3],stage=s["stage"],**s["scale"]))
            pairs.append(((i+4,g,4),(i+j,x,4)))
        tests[name]=compare(here,3,pairs,"development",name+"-",name,lambda s:verify(s,name))
        group=[r for r in contrast if r["method"]==name]
        means[name]={k:mean(r[k] for r in group) for k in ["ap","old","learn","last"]}
        tests[name]["benefit"]=(all(r["ap"]>1.e-8 for r in group) and means[name]["ap"]>=1.-1.e-8
                              and means[name]["old"]>1.e-8 and means[name]["learn"]>=-2.5-1.e-8
                              and means[name]["last"]>=-2.5-1.e-8)
        actual_ap=mean(mean(x["stages"][-1]["all"])*100 for _,(_,x,_) in pairs)
        if tests[name]["passed"] and tests[name]["benefit"] and actual_ap>plan["min_ap"]+1.e-8:
            winner.append((actual_ap,name))
    assert len(diag)==8 and len(changes)==64 and len(scales)==36
    result=dict(tests=tests,means=means,
                interaction={k:means["linked"][k]-means["soft"][k] for k in means["linked"]},
                selection=max(winner)[1] if winner else None)
    for name,rows in [("scale",scales),("interventions",changes),("adjacent",diag),("switch",phases),
              ("cells-group",cells),("stages",stages),("vs-prior",contrast),("constraints",logs)]:
        save(out,name,rows)
    (out/"decision.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result["means"],result["interaction"],result["selection"])


if __name__=="__main__":
    analyze()
