"""Verification and seed-level, raw-count recomputation. CPU standard library only."""
import csv
import json
from pathlib import Path
from statistics import mean,median,stdev
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from matrix_independent_v380.check import out,cells,verify,validate,prerequisite
from matrix_alignment_v379.analyze import contrasts,metrics

roles=("continuous","response","restart","fogo")


def write(name,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (out/f"{name}.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summarize(r,p,arm,index,counts):
    order,seed=r["job"][2:4]
    g=cells(r,p,order,seed,arm)
    tag=dict(order=order,seed=seed,rule=arm,source=380,row=index)
    perc={}
    for (i,j),(h,n) in g.items():
        counts.append(dict(**tag,stage=i+1,position=j+1,domain=p["orders"][order][j],hits=h,n=n))
        perc[i,j]=100*h/n
    end=[perc[3,j]for j in range(4)]
    acquired=[perc[j,j]for j in range(4)]
    drop=mean(acquired[:3])-mean(end[:3])
    assert abs(mean(end)-mean(acquired)+.75*drop)<1.e-7
    assert abs(100*r["metrics"]["cl/bwt"]+drop)<1.e-7
    af=100*r["metrics"]["cl/forgetting"]
    assert af>=drop-1.e-7
    z=r["stages"]
    steps=sum(t["steps"]for t in z)
    seconds=sum(t["secs"]+t["exit_s"]for t in z)
    return dict(**tag,ap=mean(end),old=mean(end[:3]),last=end[-1],learn=mean(acquired),
                old_learn=mean(acquired[:3]),drop=drop,af=af,worst_old=min(end[:3]),
                micro=100*sum(g[3,j][0]for j in range(4))/sum(g[3,j][1]for j in range(4)),
                train=sum(r["info"]["train"]),test=sum(r["info"]["tests"]),
                steps=steps,peak_mib=max(t["peak"]for t in z)/2**20,
                state_mib=max(t["history"] for t in z)/2**20 if arm!="fogo" else None,
                codebook_mib=max(t["history"] for t in z[:3])/2**20 if arm=="fogo" else None,
                seconds=r["elapsed"],stage_seconds=seconds,per_step_ms=1000*seconds/steps,
                first_grad=z[0]["head_norm"],gpu=r["gpu"])


def collect(partial=False):
    p=validate()
    data={}
    counts=[]
    sizes={}
    for i,(o,s,role) in enumerate(p["jobs"]):
        f=out/f"run-{i}.json"
        if partial and not f.exists():
            continue
        x=verify(i,f,p)
        data[o,s,role]=summarize(x,p,role,i,counts)
        for j,d in enumerate(p["orders"][o]):
            stats=tuple(x["info"][k][j] for k in ("train","tests","by_class"))
            assert stats==sizes.setdefault(d,stats)
    if not partial:
        assert len(data)==24 and len(counts)==240 and len(list(out.glob("run-*.json")))==24
        assert len(set(r["steps"]for r in data.values()))==1
        assert len(sizes)==4
    return data,counts


def domains(counts):
    grid={(r["order"],r["seed"],r["rule"],r["stage"],r["position"]):
          100*r["hits"]/r["n"] for r in counts}
    rows=[]
    for r in counts:
        if r["stage"]!=4:
            continue
        o,s,a,j=r["order"],r["seed"],r["rule"],r["position"]
        acq=grid[o,s,a,j,j]
        end=grid[o,s,a,4,j]
        rows.append(dict(order=o,seed=s,rule=a,domain=r["domain"],position=j,n=r["n"],
                         learn=acq,end=end,drop=acq-end,old=int(j<4)))
    assert len(rows)==96
    return rows


def readouts(p,counts):
    """The planned size-weighted score and the trainer's separate joint forward pass."""
    rows=[]
    for i,(o,s,a) in enumerate(p["jobs"]):
        result=json.loads((out/f"run-{i}.json").read_text())
        parts=[v for v in counts if v["row"]==i and v["stage"]==4]
        assert len(parts)==4
        n=sum(v["n"]for v in parts)
        split=sum(v["hits"]for v in parts)
        joint=round(n*result["metrics"]["final/acc_full"])
        audit=result.get("readout_check",{})
        assert joint==split or audit
        flags=result.get("precision_check",{})
        extra={}
        if flags:
            extra={k:flags[k]for k in ("matmul_tf32","conv_tf32","native_within","deterministic")}
            for view in ("strict","padded"):
                extra.update({view+"_"+k:v for k,v in flags[view].items()if k not in ("n","split_hits")})
                extra[view+"_split_count"]=sum(flags[view]["split_hits"])
        rows.append(dict(row=i,order=o,seed=s,rule=a,n=n,split=split,joint=joint,
                         hits_delta=joint-split,weighted_split=100*split/n,
                         weighted_joint=100*joint/n,audited=int(bool(audit)),**extra,
                         **{k:v for k,v in audit.items()if k not in ("n","combined_hits","split_hits")}))
    return rows


def main():
    prior=prerequisite()
    data,counts=collect()
    summary=[]
    for rule in roles:
        group=[r for r in data.values()if r["rule"]==rule]
        assert len(group)==6
        timing=dict(median_seconds=median(q["seconds"]for q in group),
                    median_ms=median(q["per_step_ms"]for q in group),
                    peak_mib=max(q["peak_mib"]for q in group))
        k="state_mib" if rule!="fogo" else "codebook_mib"
        timing[k]=max(q[k]for q in group)
        summary.append(dict(rule=rule,**{k:mean(q[k]for q in group)for k in metrics},
                            sd_ap=stdev(q["ap"]for q in group),sd_af=stdev(q["af"]for q in group),**timing))
    pairs,agg=contrasts(data)
    results={"launch_gate":prior}
    for competitor in ("continuous","fogo"):
        z={r["block"]:r for r in agg if r["left"]=="response" and r["right"]==competitor}
        q=z["all"]
        seeds=[z["seed"+str(i)]["ap"]for i in (0,1)]
        assert abs(q["ap"]-mean(seeds))<1.e-8
        result=dict(delta=q["ap"],seeds=seeds,positive=min(seeds)>0,
                    retention_improved=q["old"]>0 and q["drop"]<0,
                    learning_cost=q["learn"]<-1 or q["last"]<-1)
        if competitor=="continuous":
            result["practical"]=min(seeds)>0 and q["ap"]>=1
        results[competitor]=result
    write("readouts",readouts(validate(),counts))
    write("runs",list(data.values()))
    write("counts",counts)
    write("domains",domains(counts))
    write("summary",summary)
    write("pairs",pairs)
    write("contrasts",agg)
    (out/"decision.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    print(results)


if __name__=="__main__":
    main()
