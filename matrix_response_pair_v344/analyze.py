"""Separate response adoption from perturbation effects on an external paired stream."""
import json
import math
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_stream_v229.analyze import report,write,load,summary,transitions,prior
from matrix_split_v230.geometry import readout

out=here/"results"


def audit(r,ref):
    assert ref["job"]==r["job"] and ref["info"]==r["info"]
    rows=[]
    axes=[]
    for step,(a,b) in enumerate(zip(r["stages"],ref["stages"],strict=True),1):
        assert all(a[k]==b[k] for k in ("stored_groups","draws","rates","lr","epochs","steps","optimizer_history"))
        c=a["checks"]
        assert c["context"]==[0.] and not c.get("dual")
        assert all(d[3]==1. for d in c["prior_stats"])
        assert len(c["probes"])==c["blocks"]==22
        for i,z in enumerate(c["probes"]):
            assert z["index"]==i and 1<=z["width"]<=8
            tag=dict(rule=r["rule"],task=step,index=i,used_after_boundary=int(step<5))
            obs=dict(zip(c["pulse_fields"],z['audit'],strict=True))
            assert obs["attempted"]==1356 and obs["active"]<=obs["attempted"]
            assert 0<=z['mix']<=.7500001 and (r['rule']=='adopt' or z['mix']==0.)
            core=dict(**tag,**obs,width=z['width'],selected=z["selected"],mix=z["mix"])
            for which,key in enumerate(("left","right"),4):
                geom=dict(zip(c["pulse_terms"],z[key],strict=True))
                assert abs(geom['mass']-c['prior_stats'][i][which])<1.e-6
                core.update({key+"_"+s:t for s,t in geom.items()})
            assert all(math.isfinite(v) for k,v in core.items() if k!='rule')
            rows.append(core)
            selected=0
            for j,vals in enumerate(zip(z["slope"],z["information"],z["evidence"],z["scores"],strict=True)):
                beta,q,log_e,w=vals
                assert all(math.isfinite(v) for v in vals) and q>=0.
                assert (w>0.)==(log_e>math.log(20*z['width']) and beta>0.)
                selected+=int(w>0.)
                axes.append(dict(**tag,axis=j,estimate=beta,information=q,log_e=log_e,score=w,selected=int(w>0.)))
            assert selected==z["selected"]
    return rows,axes


def main():
    scores=report(here)
    readout(here)
    r,s=[load(out/f"run-{i}.json") for i in (0,1)]
    assert r['rule']=='adopt' and s["rule"]=="probe"
    ref=load(here.parent/"matrix_split_v230"/"results"/"run-0.json")
    evidence=[]
    same=True
    for task,(x,y) in enumerate(zip(r["stages"],s["stages"],strict=True),1):
        c,d=x["checks"],y["checks"]
        matches=all(a[k]==b[k] for a,b in zip(c["probes"],d["probes"],strict=True)
                    for k in ("audit","width","slope","information","evidence","scores"))
        if same:
            assert x["grid"]==y["grid"] and c["totals"]==d["totals"] and matches
            assert [v[:8] for v in c["prior_stats"]]==[v[:8] for v in d["prior_stats"]]
        for z in c["probes"]:
            h,w=c["prior_stats"][z["index"]][:2]
            evidence.append(dict(task=task,index=z["index"],rows=h,cols=w,
                axes=z["width"],chosen=z["selected"],mix=z["mix"],active=int(z["audit"][1]),
                attempted=int(z["audit"][0]),enters_next=int(task<5 and z["mix"]>1.e-10),
                same_input_history=int(same),same_metrics=int(x["grid"]==y["grid"]),
                same_probe_statistics=int(matches),temporary_bytes_per_task=c['pulse_bytes']))
        same=bool(same and all(z["mix"]<=1.e-10 for z in c["probes"]))
    write(out,"boundary",evidence)
    both=[audit(v,ref) for v in (r,s)]
    matrices,axes=([row for pair in both for row in pair[i]] for i in (0,1))
    controls={"adopt":r,"probe":s,"fixed":ref,"FOGO":prior("ten",0,"reference")}
    metrics={k:summary(x,transitions(x)) for k,x in controls.items()}
    pairs=[]
    for a,b in (("adopt","probe"),("adopt","fixed"),("probe","fixed"),("adopt","FOGO")):
        d={k:metrics[a][k]-metrics[b][k] for k in metrics[a]}
        ok=d["old"]>1.e-6
        if b=="FOGO":
            ok &= d["AP"]>=2.-1.e-6 and min(d["learn"],d["last"])>=-2.500001
        else:
            ok &= d["AP"]>=.5-1.e-6 and d["end_loss"]<-1.e-6 and min(d["learn"],d["last"],d["within"])>=-1.000001
        pairs.append(dict(left=a,right=b,**d,passed=int(ok)))
    checks=[]
    for arm in ("adopt","probe"):
        data=[x for x in matrices if x["rule"]==arm]
        used=[x for x in data if x['used_after_boundary']]
        relative=sum(x["large_bound"] for x in data)/sum(x["attempted"] for x in data)
        peak=max(max(x['max_radius'],x['max_half_work']) for x in data)
        gap=max(x[k+"_"+q] for k in ("left","right") for q in ("gap","trace_error") for x in data)
        changes=sum(max(x["left_change"],x["right_change"])>1.e-6 for x in used)
        checks.append(dict(rule=arm,eligible=sum(x["width"] for x in used),
            selected=sum(x["selected"] for x in used),altered=changes,last_selected=sum(x["selected"] for x in data if x['task']==5),
            total_probes=int(sum(x["attempted"] for x in data)),max_error=max(x["max_bound"] for x in data),
            injection_energy=sum(x["injected_sq"] for x in data)/sum(x["step_sq"] for x in data),
            bound_failure=relative,max_excess=peak,truncation_gap=gap,
            valid=relative<=.001 and peak<=.001 and gap<1.e-5))
    accepted=all(x['valid'] for x in checks) and checks[0]['altered']>0 and all(x["passed"] for x in pairs[:2])
    verdict=dict(checks=checks,passes_both=accepted,external=bool(pairs[-1]["passed"]))
    for name,items in [("comparison",[dict(name=k,**v) for k,v in metrics.items()]),("effects",pairs),
                       ("matrices",matrices),("axes",axes)]:
        write(out,name,items)
    (out/"decision.json").write_text(json.dumps(verdict,indent=2,allow_nan=False)+"\n")
    print(verdict)


if __name__=="__main__":
    main()
