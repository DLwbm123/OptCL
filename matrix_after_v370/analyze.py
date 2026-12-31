"""Compute seed-paired component effects from development split counts."""
import json,math,sys
from itertools import product
from statistics import mean,stdev
from pathlib import Path

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from matrix_validation_v365 import analyze as parent
from matrix_after_v370.study import validate,orders,units,counts

out=here/"results"
models=("transformer","cnn")
keys=("photo_first","photo_final","photo_change","last","ap","cos_all","cos_body","cos_head")


def retrieve(partial=False):
    plan=validate()
    old,_=parent.get(parent.validate())
    paired={k:r for k,r in old.items()if k[3]=="fresh1"}
    assert len(paired)==10
    fresh=[]
    for k,r in paired.items():
        fresh.append(dict(source=365,**r))
    rows={}
    cells=[]
    prefix={}
    for i,job in enumerate(plan["jobs"]):
        path=out/f"run-{i}.json"
        if partial and not path.exists():
            continue
        d=json.loads(path.read_text())
        m,o,s,arm=job
        assert d["device"]==4 and d["sequence"]==orders[o]
        assert d["row"]==i and d["job"]==job and d["version"]==370
        assert d["split"]=="decision" and math.isfinite(d["elapsed"]) and d["elapsed"]>0
        assert 0<=d["max_gram"]<.001
        if arm=="fresh_reset":
            r,scores=parent.getrow(i,job,d,370)
            paired[tuple(job)]=r
            fresh.append(dict(source=370,**r))
            cells+=scores
            continue
        assert len(d["stages"])==len(orders[o])
        t=0
        pp=orders[o].index("photo")
        assert pp==len(orders[o])-2
        for j,(a,b) in enumerate(zip(d["stages"],orders[o],strict=True)):
            t+=165 if o==6 and b=="sketch" else 15*units[b]
            assert a["tick"]==t and a["total"]==[counts[k]for k in orders[o][:j+1]]
            assert a["peak"]>0 and a["state"]>0
            for name,h,n in zip(orders[o][:j+1],a["hits"],a["total"],strict=True):
                assert type(h)==int and 0<=h<=n
                cells.append(dict(row=i,group=m,order=o,seed=s,arm=arm,stage=j+1,
                                  epoch=a["epoch"],domain=name,tick=t,hits=h,n=n,accuracy=100*h/n))
        assert d["tick"]==t==(480 if o>=5 else 780)
        if o>=5:
            signature=(d["probe"]["prefix"],*[t["hits"]for t in d["stages"][:-1]])
            assert prefix.setdefault((m,s),signature)==signature
        a,b=d["stages"][-2:]
        now=100*a["hits"][pp]/135
        final=100*b["hits"][pp]/135
        cos=d["probe"]["cos"]
        assert set(cos)=={"all","body","head"} and all(abs(v)<=1+1.e-8 for v in cos.values())
        rows[tuple(job)]=dict(row=i,group=m,order=o,seed=s,arm=arm,
                         final_domain=orders[o][-1],photo_first=now,photo_final=final,
                         photo_change=final-now,last=100*b["hits"][-1]/b["total"][-1],
                         ap=mean(100*h/n for h,n in zip(b["hits"],b["total"])),
                         **{"cos_"+k:v for k,v in cos.items()},tick=t,elapsed=d["elapsed"],
                         peak_mib=max(q["peak"]for q in d["stages"])/2**20,gram=d["max_gram"])
    if not partial:
        assert len(list(out.glob("run-*.json")))==90 and len(rows)==80 and len(cells)==740
        assert len(prefix)==10 and len(paired)==20
    return paired,fresh,rows,cells


def estimate(m,setting,kind,key,values):
    assert len(values)==5
    x=mean(values)
    h=parent.t4*stdev(values)/math.sqrt(5)
    pv=sum(abs(sum(u*v for u,v in zip(values,sign)))>=abs(sum(values))-1.e-10
           for sign in product((-1,1),repeat=5))/32
    return dict(group=m,design=setting,comparison=kind,metric=key,delta=x,
                lower=x-h,upper=x+h,positive=sum(v>1e-10 for v in values),
                negative=sum(v< -1e-10 for v in values),
                tie=sum(abs(v)<=1e-10 for v in values),two_sided_sign_flip=pv)


def assess(rows,seeds):
    pairs=[]
    stats=[]
    summary=[]
    flags={}
    for m in models:
        for label,a,b,ctrl in (("full",3,4,"none"),("branch",5,6,"stop")):
            for o in (a,b):
                for arm in ("window",ctrl):
                    summary.append(dict(group=m,design=label,order=o,arm=arm,
                          **{k:mean(rows[m,o,s,arm][k] for s in seeds)for k in keys}))
            for s in seeds:
                p=rows[m,a,s,"window"]
                q=rows[m,a,s,ctrl]
                u=rows[m,b,s,"window"]
                v=rows[m,b,s,ctrl]
                for metric in keys:
                    x=p[metric]-q[metric]
                    y=u[metric]-v[metric]
                    pairs.append(dict(group=m,design=label,seed=s,metric=metric,art=x,sketch=y,
                                  interaction=y-x,baseline_art_minus_sketch=q[metric]-v[metric],
                                  active_art_minus_sketch=p[metric]-u[metric]))
            for k in keys:
                r=[p for p in pairs if p["group"]==m and p["design"]==label and p["metric"]==k]
                for what in ("art","sketch","interaction","baseline_art_minus_sketch","active_art_minus_sketch"):
                    stats.append(estimate(m,label,what,k,[z[what]for z in r]))
            def item(c,k="photo_final"):
                return next(z for z in stats if z["group"]==m and z["design"]==label
                         and z["metric"]==k and z["comparison"]==c)
            signs=item("art")["delta"]<=0 and item("sketch")["delta"]>0
            flags[m+"_"+label]=dict(signs=signs,interaction_positive=item("interaction")["positive"],
                          support=signs and (label=="full" or item("interaction")["positive"]>=4),
                          larger_art_cosine=item("baseline_art_minus_sketch","cos_all")["delta"]>0)
    return pairs,stats,summary,flags


def main():
    p=validate()
    paired,fresh,rows,cells=retrieve()
    seeds,stats=parent.compare(paired,p["legacy_seeds"],{"transformer":[("fresh1","fresh_reset")]})
    d={r["metric"]:r for r in stats if r["order"]=="both"}
    effects,results,summary,flags=assess(rows,p["seeds"])
    flags["fresh_response"]=d["ap"]["delta"]>0 and d["ap"]["positive"]>=4 and d["old"]["delta"]>0 and d["last"]["delta"]>=-1
    for name,rs in (("counts",cells),("fresh",fresh),("fresh_paired",seeds),("fresh_contrasts",stats),
            ("runs",list(rows.values())),("paired",effects),("contrasts",results),("summary",summary)):
        parent.write(out/(name+".csv"),rs)
    (out/"decision.json").write_text(json.dumps(flags,indent=2)+"\n")
    print(flags)


if __name__=="__main__":
    main()
