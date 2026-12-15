"""Rebuild summary tables from a complete phase. Standard library only."""
from pathlib import Path
from collections import defaultdict
from statistics import mean, stdev
import csv
import json
import math
import sys

out = Path("results")
cfg = json.loads(Path("lock.json").read_text())


def fname(n,m,p,a):
    return out/f"run-{n}-{m}-{p}-{a}.json"


def load(n):
    phase = json.loads(Path(f"phase{n}.json").read_text())
    jobs = [(tuple(job),v["gpu"]) for v in phase["slots"].values() for job in v["work"]]
    assert len(set(t for t,_ in jobs))==len(jobs)
    paths = {fname(n,*job) for job,g in jobs}
    assert paths==set(out.glob(f"run-{n}-*.json")),("incomplete or unexpected",len(paths))
    assert json.loads((out/f"check-{n}.json").read_text())["gate"]=="pass"
    origin = {}
    records = {}
    seen_classes = {}
    for (m,p,a),gpu in sorted(jobs):
        r = json.loads(fname(n,m,p,a).read_text())
        assert r["phase"]==n and r["job"]==[m,p,a] and r["model"]==cfg["models"][m]
        assert r["device"]==gpu and [r["order"],r["seed"]]==phase["pairs"][p]
        assert r["classes"]==seen_classes.setdefault(r["order"],r["classes"])
        assert all(len(c)==10 for c in r["classes"]) and sorted(sum(r["classes"],[]))==list(range(100))
        s = r["stages"]
        assert r["split"]=="development" and len(s)==10
        assert r["elapsed"]>0 and len(r["classes"])==10
        if a!=99:
            start = [s[0][k] for k in ("seen","within","groups")]
            assert origin.setdefault((m,p),start)==start
        for i,b in enumerate(s,1):
            assert b["stage"]==i and b["frozen"]==10*(i-1) and b["steps"]==540
            assert b["loop"]>0 and b["peak"]>0 and b["state"]>0
            assert len(b["within"])==len(b["seen"])==len(b["groups"])==i
            for j,(w,u,v) in enumerate(zip(b["within"],b["seen"],b["groups"])):
                assert len(v)==i and sum(v)==500 and min(v)>=0 and 0<=u<=w<=500
                assert w-u<=500-v[j]<=500-u
            if a==99:
                assert b["rates"]==cfg["rates"]
                assert b["loaded"]==(None if i==1 else s[i-2]["frozen_centers"])
                for part,q in b["frozen_centers"].items():
                    assert q["tasks"]==list(range(i))
                    assert q["centers"]>(0 if i==1 else b["loaded"][part]["centers"])
            elif i>=2:
                v=b["verify"]
                assert v["history_count"]==i-1 and v["prior_rank"]==8*(i-1)
                keys = ["signature_error","previous_turn_error"]
                spec = None if n==0 else phase["arms"][str(a)]
                if not spec or spec["rule"] not in ("ball","length","instant"):
                    keys+=["slope_error","current_error"]
                else:
                    keys+=["work_error","excess_error","distance_error","matching_error"]
                assert max(v[k] for k in keys)<1e-4
                if "allocation" in v:
                    assert v["allocation"]["error"]<1e-4
                    if "all_price" in v["allocation"]:
                        z=v["allocation"]
                        assert z["kept"]>0 and 0<=z["outward"]<=z["all_price"]+1e-6
                        assert abs(z["mean_progress"]-1)<1e-4
                        if spec["rule"]=="signed_neutral":
                            assert z["new_scale"]==1
                if "outside" in v:
                    z=v["outside"]
                    assert z["count"] and max(z[k] for k in ("span_error","norm_error","increase_error","floor_error"))<1e-4
                if "side" in v:
                    z=v["side"]
                    assert z["kept"] and max(z[k] for k in ("span_error","slope_error","matching_error","objective_error"))<1e-4
                if not n:
                    assert len(b["trace"])==[20,49][m]
                if i in phase["audit"]:
                    d=b["probe"]
                    assert d["restore"]["all"][1]==s[0]["within"][0]
                    assert d["restore"]["raw"]==[b[k][j] for j in (0,-1) for k in ("seen","within")]
        records[m,p,a] = r
    return records


def scores(s):
    diag = [b["seen"][i]/5 for i,b in enumerate(s)]
    peak = [max(b["seen"][j] for b in s[j:])/5 for j in range(9)]
    final = [z/5 for z in s[-1]["seen"]]
    old = mean(final[:9])
    levels = {}
    for key in ["seen","within"]:
        now,next_,end = [mean(s[t(j)][key][j]/5 for j in range(9)) for t in (lambda j:j,lambda j:j+1,lambda j:9)]
        levels[key]=(now,next_,end)
    a,b,c=levels["seen"]
    u,v,w=levels["within"]
    assert abs(mean(final)-(.9*old+.1*diag[-1]))<1e-9
    z = dict(acc=mean(final),af=mean(peak)-old,old=old,early=mean(final[:5]),first=final[0],
             plastic=mean(diag),last=diag[-1],aaa=mean(mean(b["seen"])/5 for b in s),
             within=w,competition=w-c,entry=a,next=b,entry_local=u,next_local=v,first_drop=a-b,
             first_local=u-v,first_cross=a-b-u+v,later_drop=b-c,later_local=v-w,later_cross=b-c-v+w,
             peak_bias=mean(peak)-a,new_local=s[-1]["within"][-1]/5,
             to_last=mean(g[-1] for g in s[-1]["groups"][:-1])/5,
             old_early_local=mean(s[-1]["within"][:5])/5,
             minutes=sum(b["loop"]+b["boundary"] for b in s)/60,
             state=max(b["state"] for b in s[:-1])/2**20,peak=max(b["peak"] for b in s)/2**20)
    assert abs(z["af"]-sum(z[t] for t in ["peak_bias","first_local","first_cross","later_local","later_cross"]))<1e-8
    return z


def trajectory(r):
    for b in r["stages"]:
        for i,(s,w) in enumerate(zip(b["seen"],b["within"]),1):
            yield dict(stage=b["stage"],task=i,seen=s/5,within=w/5,gap=(w-s)/5,
                       to_latest=b["groups"][i-1][-1]/5)


def evidence(r):
    for b in r["stages"]:
        if "probe" not in b:
            continue
        q=b["probe"]
        for group,v in q["restore"].items():
            raw=q["restore"]["raw"]
            yield "restore",dict(stage=b["stage"],group=group,
                old=v[0]/5,within=v[1]/5,new=v[2]/5,new_local=v[3]/5,
                d_old=(v[0]-raw[0])/5,d_within=(v[1]-raw[1])/5,
                d_new=(v[2]-raw[2])/5,d_new_local=(v[3]-raw[3])/5)
        for j,(cos,cka) in enumerate(q["feature"]):
            yield "feature",dict(stage=b["stage"],index=j,cos=cos,cka=cka)
        z=q["layer"]
        if "missing" in q:
            a=[(z[k],v) for k,v in q["missing"].items()]
            m,g=sum(r[1] for r,v in a),sum(r[4] for r,v in a)
            yield "left",dict(stage=b["stage"],left_move=100*sum(v[0] for r,v in a)/m,
                        left_grad=100*sum(v[1] for r,v in a)/g,
                        right_move=100*sum(r[2] for r,v in a)/m,right_grad=100*sum(r[5] for r,v in a)/g,
                        random_grad=100*sum(v[2] for r,v in a)/g)
        for group,entries in (("matrix",[v for v in z.values() if len(v)==7]),
                              ("aux",[v for v in z.values() if len(v)==2]),
                              ("token",[v for k,v in z.items() if k.endswith(("pos_embedding","class_token"))]),
                              ("vector",[v for k,v in z.items() if len(v)==2 and not k.endswith(("pos_embedding","class_token"))])):
            if not entries:
                continue
            w,d,*other=map(sum,zip(*entries))
            info=dict(stage=b["stage"],group=group,param_norm=math.sqrt(w),move=math.sqrt(d),
                      relative=math.sqrt(d/max(1e-23,w)))
            if other:
                pr,rr,g,gp,gr=other
                info.update(projected=100*pr/d,random=100*rr/d,gradient=100*gp/g,grad_random=100*gr/g)
            yield "coverage",info
        for k,v in z.items():
            row=dict(stage=b["stage"],name=k,param_sq=v[0],drift_sq=v[1])
            if len(v)>2:
                row.update(zip(("projected_sq","random_sq","gradient_sq","gradient_projected_sq","gradient_random_sq"),v[2:]))
            yield "layers",row


def table(p,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,keys,lineterminator="\n")
        w.writeheader()
        for r in rows:
            assert all(math.isfinite(v) for v in r.values() if isinstance(v,float))
            w.writerow({k:(round(v,9) if isinstance(v,float) else v) for k,v in r.items()})


def analyze(n):
    records=load(n)
    tables=defaultdict(list)
    by=defaultdict(dict)
    for (m,p,a),r in records.items():
        key=dict(model=r["model"],arm=a,pair=p,order=r["order"],seed=r["seed"])
        v=scores(r["stages"])
        by[m,a][p]=v
        tables["streams"].append(dict(**key,**v,seconds=r["elapsed"],gpu=r["device"]))
        for row in trajectory(r):
            tables["cells"].append(dict(**key,**row))
        for name,row in evidence(r):
            tables[name].append(dict(**key,**row))
        for stage in r["stages"]:
            if "allocation" in stage.get("verify",{}):
                tables["allocation"].append(dict(**key,stage=stage["stage"],**stage["verify"]["allocation"]))
            if "side" in stage.get("verify",{}):
                tables["side"].append(dict(**key,stage=stage["stage"],**stage["verify"]["side"]))
            if "outside" in stage.get("verify",{}):
                tables["outside"].append(dict(**key,stage=stage["stage"],**stage["verify"]["outside"]))
            if "proposal" in stage.get("verify",{}):
                for tag,values in stage["verify"]["proposal"].items():
                    tables["proposal"].append(dict(**key,stage=stage["stage"],group=tag,**values))
            if "trace" in stage and n==0:
                sums=list(map(sum,zip(*stage["trace"].values())))
                tables["steps"].append(dict(**key,stage=stage["stage"],path=sums[0],energy=sums[1],
                  share=100*sums[2]/sums[1],positive=100*sums[3]/(len(stage["trace"])*540),
                  signed=sums[4]))
            if a==99:
                t=stage
                tables["transfers"].append(dict(**key,stage=t["stage"],**{
                    part+"_"+label:0 if t[label] is None else t[label][part]["centers"]
                    for label in ("loaded","frozen_centers") for part in ("backbone","head")}))
    for (m,a),rows in sorted(by.items()):
        keys=next(iter(rows.values())).keys()
        key=dict(model=cfg["models"][m],arm=a)
        avg={t:mean(r[t] for r in rows.values()) for t in keys}
        sd={t+"_sd":stdev(r[t] for r in rows.values()) for t in keys if len(rows)>1}
        tables["summary"].append(dict(**key,n=len(rows),**avg,**sd))
        print(*key.values(),len(rows),*(round(avg[k],2) for k in ("acc","af","old","early","plastic","last","within")))
        for ref in sorted(arm for i,arm in by if i==m and arm!=a):
            if set(by[m,ref])!=set(rows):
                continue
            for p,v in sorted(rows.items()):
                tables["deltas"].append(dict(**key,ref=ref,pair=p,**{t:v[t]-by[m,ref][p][t] for t in keys}))
    for name,rows in tables.items():
        table(out/f"{name}-{n}.csv",rows)
    return tables


if __name__=="__main__":
    for path in sorted(Path(".").glob("phase[0-9]*.json")):
        n=int(path.stem[5:])
        if len(sys.argv)==1 or str(n) in sys.argv[1:]:
            print("phase",n,"model arm n acc af old first5 plastic last within")
            analyze(n)
