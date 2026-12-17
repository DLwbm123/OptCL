"""Secondary diagnostics only, after the frozen four-arm comparison."""
from statistics import mean
from analyze import here,old,out,read,save


def time_profile(r):
    a=r["stages"]
    assert len(a)==10
    v=[[h/5. for h in s["hits"]] for s in a]
    within=mean(s["within"][-1]/5. for s in a)
    first=mean(b[-1] for b in v)
    switch=sum(v[j][j]-v[j+1][j] for j in range(9))/10
    late=sum(v[j+1][j]-v[-1][j] for j in range(9))/10
    final=mean(v[-1])
    assert abs(final-first+switch+late)<1.e-6
    return dict(learn=first,switch=switch,later=late,ap=final,within_learn=within,cross_learn=within-first)


def budget(data):
    a=[s["allocation"] for s in data]
    w=sum(z["carried_base"]+z["fresh_base"] for z in a)
    p=sum(z["carried_actual"]+z["fresh_actual"] for z in a)
    return dict(ratio=p/w,b=mean(z["factor"] for z in a),carried=mean(z["carried_norm"] for z in a),
                fresh=mean(z["fresh_norm"] for z in a))


def run():
    assert (out/"decision.json").is_file()
    plan=read(here/"plan.json")
    times,work=[],[]
    for m,k in enumerate(plan["models"]):
        for role in ("full","reserve","natural","combined","previous"):
            if role=="previous":
                records=[read(old/f"run-1-{m}-{i}-1.json") for i in (0,1)]
            else:
                records=[read(out/f"run-{i}.json") for i,(job,rule) in
                         enumerate(zip(plan["jobs"],plan["rules"],strict=True)) if rule==role and job[1]==m]
            assert len(records)==2
            d=[time_profile(r) for r in records]
            times.append(dict(model=k,role=role,**{u:mean(v[u] for v in d) for u in d[0]}))
            if role=="previous":
                continue
            for stage in (0,2,10):
                costs=[budget(r["stages"][stage-1:stage] if stage else r["stages"][1:]) for r in records]
                work.append(dict(model=k,role=role,stage=stage or "2-10",
                                 **{u:mean(v[u] for v in costs) for u in costs[0]}))
    save(out,"timing",times)
    save(out,"allocation",work)


if __name__=="__main__":
    run()
