"""Standard Adam reference, exact cohorts and tests from the frozen protocol."""
from pathlib import Path
import math,json,sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_validation_v365 import analyze as parent
from matrix_validation_v365.explain import decompose
from matrix_pulse_v369.analyze import calibration
from matrix_marginal_v372.study import validate

out=here/"results"
arms=("metric","identity","sign","reset")


def getall(partial=False):
    p=validate()
    origin=parent.validate()
    assert p["seeds"]==origin["seeds"] and p["lr_adam"]==origin["lr_adam"]
    assert p["constant"]==calibration()
    prev,c0=parent.get(origin)
    prev={k:r for k,r in prev.items()if r["arm"]=="adam"}
    c0=[r for r in c0 if r["arm"]=="adam"]
    new,c1=parent.get(p,partial=partial,resultdir=out)
    for rows,cells,version in ((prev,c0,365),(new,c1,372)):
        for r in rows.values():
            r["source"]=version
        for c in cells:
            c["source"]=version
    assert len(prev)==25 and len(c0)==280 and not set(prev)&set(new)
    return {**prev,**new},c0+c1


def audit(p):
    stats=[]
    for i,(model,o,s,a) in enumerate(p["jobs"]):
        d=json.loads((out/f"run-{i}.json").read_text())
        v=d["diagnostics"]
        assert all(math.isfinite(x)for x in v.values())
        assert v["max_inverse_error"]<1e-5 and v["force_sq"]>0 and v["before"]>0
        assert 0<=v["changed"]<=v["active"] and v["change_sq"]>0
        r=math.sqrt(v["resid_sq"]/v["force_sq"])
        stats.append(dict(row=i,group=model if o else "mixed",seed=s,order=o,arm=a,**v,
                     changed_rate=v["changed"]/v["active"],relative_kkt=r,
                     gap_bound=2*math.sqrt(v["resid_sq"]/v["change_sq"]),
                     relative_gain=(v["before"]-v["after"]-v["movement"])/v["before"]))
    parent.write(out/"diagnostics.csv",stats)


def judge(diffs):
    data={(r["candidate"],r["control"],r["group"],r["metric"]):r for r in diffs
          if r["order"] in ("both",0)}
    groups=("cnn","transformer")
    def d(a,g,k="ap"):
        return data[a,"adam",g,k]["delta"]
    def check(a):
        flags={g:d(a,g)>0 and d(a,g,"old")>0 and d(a,g,"last")>=-1 for g in groups}
        flags["mixed"]=d(a,"mixed")>=-.5
        flags["size"]=max(d(a,g,"old")for g in groups)>=1
        flags["positive"]=all(data[a,"adam",g,"ap"]["positive"]>=4 for g in groups)
        flags["performance"]=all(flags.values())
        return flags
    def test(b):
        return all(data["metric",b,g,"ap"]["delta"]>0 for g in groups) and max(
            data["metric",b,g,"ap"]["positive"]for g in groups)>=4
    result={a:check(a) for a in arms[:2]}
    result["attribution"]={a:test(a)for a in arms[1:]}
    m,e=(result[a]["performance"]for a in arms[:2])
    result["confirm"]="metric" if m and (not e or test("identity")) else ("identity" if e else None)
    return result


def main():
    p=validate()
    rows,cells=getall()
    assert len(rows)==125 and len(cells)==1400
    pairs=[(a,"adam") for a in arms]+[("metric",b)for b in arms[1:]]
    seeds,diffs=parent.compare(rows,p["seeds"],{g:pairs for g in ("transformer","cnn","mixed")})
    for filename,data in [("runs",list(rows.values())),("counts",cells),("summary",parent.summaries(rows)),
                          ("seed_differences",seeds),("contrasts",diffs)]:
        parent.write(out/(filename+".csv"),data)
    audit(p)
    decompose(here,"metric")
    result=judge(diffs)
    (out/"decision.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()
