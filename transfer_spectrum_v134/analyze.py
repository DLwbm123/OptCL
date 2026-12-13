"""Recompute every paired match and decision using only scalar diagnostics."""
import csv
import json
from pathlib import Path
from itertools import combinations, product
from statistics import mean, median
from math import isfinite, sqrt

out=Path("results")
cfg=json.loads(Path("lock.json").read_text())
models=cfg["settings"]
arms=cfg["arms"]
tests=["concentration","step_c","op","fro","coherence","consecutive"]
variants=["base","soft","sharp","scale"]


def save(file, rows):
    with (out/(file+".csv")).open("w",newline="") as fp:
        w=csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def ranks(vals):
    return [sum(x<v for x in vals)+.5*sum(x==v for x in vals) for v in vals]


def rho(xs,ys):
    a,b = ranks(xs),ranks(ys)
    a,b = [x-mean(a) for x in a],[x-mean(b) for x in b]
    den=sqrt(sum(x*x for x in a)*sum(y*y for y in b))
    return sum(x*y for x,y in zip(a,b))/den if den else None


def describe(scores, initial, spec, effective):
    old,new=scores
    ans=dict(initial=initial,old=old["seen"],new=new["seen"],
             forget=initial-old["seen"],old_nll=old["nll"],new_nll=new["nll"],
             old_within=old["within"],new_within=new["within"])
    for prefix, items in [("",spec),("product_",effective)]:
        for k in ("concentration","stable","op","fro","top5"):
            ans[prefix+k]=median(r[k] for r in items) if items else None
    return ans


def frame(r,initial):
    layers=r["layers"]
    effective=r["effective"]
    ans=dict(pct=r["pct"],index=r["index"],
             **describe(r["scores"],initial,[l["cumulative"] for l in layers],
                        [l["cumulative"] for l in effective]))
    for k in ("coherence","consecutive"):
        ans[k]=median(l[k] for l in layers)
    for prefix,items in [("",layers),("product_",effective)]:
        for k,label in zip(("concentration","op","fro","stable","top5"),("c","op","fro","stable","top5")):
            ans[prefix+"step_"+label]=median(l["step"][k] for l in items) if items else None
    return ans


def match(a,b):
    h=cfg["alignment"]
    if abs(a[0]["initial"]-b[0]["initial"])>h["initial_tol"]+1e-9:
        return None,"initial"
    options=[]
    for x,y in product(a,b):
        floor=min(x["new"],y["new"])
        gap=abs(x["new"]-y["new"])
        if floor>=h["min_new"]-1e-9 and gap<=h["new_tol"]+1e-9:
            options.append(((-floor,gap,abs(x["index"]-y["index"]),x["index"],y["index"]),x,y))
    if not options:
        return None,"new"
    _,x,y=min(options,key=lambda t:t[0])
    return (x,y),"matched"


def contrast(meta,status,x,y):
    row=dict(**meta,status=status)
    for k in ["initial","pct","old","new","forget"]+tests+["product_concentration"]:
        row["a_"+k]=x[k] if x else None
        row["b_"+k]=y[k] if y else None
    for k in tests+["product_concentration"]:
        hit=None
        if x and x[k] is not None and abs(x["forget"]-y["forget"])>=1e-6 and x[k]!=y[k]:
            hit=int((x[k]-y[k])*(x["forget"]-y["forget"])>0)
        row["hit_"+k]=hit
    return row


def count(rows,k):
    hits=[r["hit_"+k] for r in rows if r["hit_"+k] is not None]
    return dict(correct=sum(hits),n=len(hits),rate=mean(hits) if hits else None)


def analyze():
    grid={}
    frames,ends,corr,checks=[],[],[],[]
    ids={}
    jobs=[(kind,arm,seed,order) for order,seed in cfg["pairs"] for arm in arms for kind in models]
    assert len(list(out.glob("pair-??.json"))) == len(jobs)
    for i,(kind,arm,seed,order) in enumerate(jobs,1):
        r=json.loads((out/f"pair-{i:02d}.json").read_text())
        assert (r["setting"],r["arm"],r["seed"],r["order"],r["index"])==(kind,arm,seed,order,i)
        assert r["split"]=="development" and r["steps"]==(114 if kind=="language" else 540)
        assert r["norms"]==ids.setdefault((kind,seed),r["norms"])
        assert r["rates"][0]==r["rates"][1]
        if arm=="fogo":
            assert len(r["books"])==2 and min(r["books"])>0
        initial=r["initial"]["seen"]
        meta=dict(pair=i,setting=kind,arm=arm,seed=seed,order=order)
        fs=[dict(**meta,**frame(f,initial)) for f in r["frames"]]
        assert [f["pct"] for f in fs]==cfg["frames"]
        assert [f["index"] for f in fs]==[max(3,round(p*r["steps"]/100)) for p in cfg["frames"]]
        assert all(isfinite(v) for f in fs for v in f.values() if isinstance(v,float))
        assert all(len(f["layers"])==len(r["shape"]) for f in r["frames"])
        frames.extend(fs)
        grid[kind,seed,arm]=fs
        corr.append(dict(**meta,**{k:rho([f[k] for f in fs],[f["forget"] for f in fs]) for k in tests}))
        base=r["frames"][-1]
        ref=[l["cumulative"] for l in base["layers"]]
        acts=r["actions"]
        def maxdev(a,b,k):
            assert len(a)==len(b)
            return max(abs(x[k]/y[k]-1) for x,y in zip(a,b))
        soft,sharp,scale=(acts[k]["spec"] for k in variants[1:])
        check=dict(**meta,soft_fro=maxdev(soft,ref,"fro"),sharp_fro=maxdev(sharp,ref,"fro"),
                   scale_op=maxdev(scale,soft,"op"),seconds=r["seconds"],peak_mib=r["peak_mib"])
        assert max(check[k] for k in ("soft_fro","sharp_fro","scale_op"))<.001
        assert all(a["concentration"]<=b["concentration"]+1e-5<=c["concentration"]+2e-5
                   for a,b,c in zip(soft,ref,sharp))
        checks.append(check)
        for v in variants:
            z=base if v=="base" else acts[v]
            spec=ref if v=="base" else z["spec"]
            eff=[l["cumulative"] for l in base["effective"]] if v=="base" else z["effective"]
            ends.append(dict(**meta,action=v,**describe(z["scores"],initial,spec,eff)))
    save("trajectories",frames)
    save("endpoints",ends)
    save("within_run",corr)
    save("checks",checks)
    matched,final=[],[]
    for kind in models:
        for order,seed in cfg["pairs"]:
            for a,b in combinations(arms,2):
                meta=dict(setting=kind,seed=seed,a=a,b=b)
                x,y=grid[kind,seed,a],grid[kind,seed,b]
                selected,reason=match(x,y)
                matched.append(contrast(meta,reason,*(selected or (None,None))))
                final.append(contrast(meta,"final",x[-1],y[-1]))
    save("matches",matched)
    save("equal_steps",final)
    criteria=cfg["gate"]
    stats={}
    for label,rows in (("matched",matched),("final",final)):
        stats[label]={m:{k:count([r for r in rows if m=="all" or r["setting"]==m],k)
                        for k in tests+["product_concentration"]} for m in models+["all"]}
    by=stats["matched"]
    c,s=by["all"]["concentration"],by["all"]["step_c"]
    enough=c["n"]>=criteria["min_pairs"] and all(by[m]["concentration"]["n"]>=criteria["per_kind"] for m in models)
    obs=bool(enough and c["rate"]>=criteria["min_direction"] and s["rate"] is not None and c["rate"]>s["rate"])
    diffs=[]
    for kind in models:
        for other in ("base","sharp","scale"):
            left=[r for r in ends if r["setting"]==kind and r["action"]=="soft"]
            right=[r for r in ends if r["setting"]==kind and r["action"]==other]
            assert len(left)==6 and [r["pair"] for r in left]==[r["pair"] for r in right]
            diff={k:mean(a[k]-b[k] for a,b in zip(left,right)) for k in ("old","new","concentration","old_nll")}
            passed=diff["old"]>=criteria["min_gain"]-1e-9 and diff["new"]>=-criteria["max_cost"]-1e-9
            diffs.append(dict(setting=kind,versus=other,**diff,passed=passed))
    save("effects",diffs)
    change=all(r["passed"] for r in diffs)
    decision=dict(sufficient=enough,observation=obs,intervention=change,advance=obs and change,counts=stats)
    (out/"decision.json").write_text(json.dumps(decision,indent=2,allow_nan=False)+"\n")
    print({k:v for k,v in decision.items() if k!="counts"},by["all"])


if __name__=="__main__":
    analyze()
