"""Descriptive comparison on matched historical protocols, after primary validation."""
from statistics import mean
from analyze import here,out,prior,read,save


def profile(r):
    seq=r["stages"]
    t=len(seq)
    y={}
    for j,s in enumerate(seq,1):
        for i,(hits,n) in enumerate(zip(s["hits"],s["total"],strict=True),1):
            y[j,i]=100*hits/n
    a=dict(initial=y[1,1],learn=mean(y[i,i] for i in range(1,t+1)),
           ap=mean(y[t,i] for i in range(1,t+1)),old=mean(y[t,i] for i in range(1,t)),
           last=y[t,t],first=y[t,1],af=mean(max(y[j,i] for j in range(i,t+1))-y[t,i] for i in range(1,t)),
           state_bytes=max(s["state"] for s in seq))
    if t==10:
        a.update(within=mean(s/5 for s in seq[-1]["within"][:-1]))
        a["cross"]=a["within"]-a["old"]
    else:
        a.update(within=None,cross=None)
    return a


def run():
    assert (out/"decision.json").is_file()
    plan=read(here/"plan.json")
    rows,summary=[],[]
    for i,job in enumerate(plan["jobs"]):
        if plan["rules"][i]!="full":
            continue
        phase,m,j,order,seed=job
        main=read(out/f"run-{i}.json")
        stream=lambda a:read(prior/f"run-{phase}-{m}-{j}-{a}.json")
        for role,r in (("FOGO",stream(99)),("v168",stream(1)),("v169",stream(4)),("v209",main)):
            assert all(r[k]==main[k] for k in ("order","seed","phase","sequence","split","model"))
            for a,b in zip(r["stages"],main["stages"],strict=True):
                assert all(a[k]==b[k] for k in ("nparam","steps","frozen","total"))
            rows.append(dict(phase=phase,model=main["model"],order=order,seed=seed,role=role,**profile(r)))
    for phase in (4,5):
        for model in plan["models"]:
            for role in ("FOGO","v168","v169","v209"):
                group=[r for r in rows if (r["phase"],r["model"],r["role"])==(phase,model,role)]
                assert len(group)==4
                data={k:mean(q[k] for q in group) if group[0][k] is not None else None
                      for k in list(group[0])[5:]}
                summary.append(dict(phase=phase,model=model,role=role,n=4,**data))
                print(phase,model,role,*[round(data[k],3) for k in ("ap","af","initial","old","learn","last")])
    save(out,"archive-runs",rows)
    save(out,"archive-summary",summary)


if __name__=="__main__":
    run()
