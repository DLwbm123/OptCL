"""Post-hoc matched comparisons of different optimizer versions, with no new training."""
from collections import defaultdict
from statistics import mean
from pathlib import Path
import csv
import json

here=Path(__file__).resolve().parent
root=here.parent
out=here/"results"
measures=("ap","af","old","last","learn","initial","first","within","cross","steps")


def read(folder,name):
    return json.loads((root/folder/"results"/name).read_text())


def save(name,rows):
    with (out/name).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k:round(v,8) if isinstance(v,float) else v for k,v in r.items()})


def metrics(data,setting):
    a={}
    stages=data["stages"]
    n=len(stages)
    for t,s in enumerate(stages,1):
        if setting=="class":
            counts=[k/5 for k in s["seen"]]
        elif setting=="task":
            counts=[k*100 for k in s["masked"]]
        else:
            counts=[k*100/l for k,l in zip(s["hits"],s["total"],strict=True)]
        assert len(counts)==t
        for j,k in enumerate(counts,1):
            a[t,j]=k
    old=mean(a[n,j] for j in range(1,n))
    within=mean(k/5 for k in stages[-1]["within"][:-1]) if setting=="class" else None
    return dict(ap=mean(a[n,j] for j in range(1,n+1)),
                af=mean(max(a[t,j] for t in range(j,n+1))-a[n,j] for j in range(1,n)),
                old=old,last=a[n,n],learn=mean(a[j,j] for j in range(1,n+1)),
                initial=a[1,1],first=a[n,1],within=within,
                cross=within-old if within is not None else None,steps=sum(s["steps"] for s in stages))


def add(rows,setting,model,tag,group):
    first=next(iter(group.values()))
    for role,stream in group.items():
        if setting=="task":
            assert first["info"]==stream["info"] and first["job"][:4]==stream["job"][:4]
        else:
            attributes=["model","order","seed","split","classes" if setting=="class" else "sequence"]
            assert all(first[k]==stream[k] for k in attributes)
            for x,y in zip(first["stages"],stream["stages"],strict=True):
                assert x["steps"]==y["steps"]
                if setting=="domain":
                    assert x["total"]==y["total"] and x["nparam"]==y["nparam"]
                else:
                    assert x["frozen"]==y["frozen"]
        rows.append(dict(setting=setting,model=model,seed=tag,role=role,**metrics(stream,setting)))


def run():
    rows=[]
    for m,model in enumerate(["ResNet-18","DeiT-Tiny"]):
        for j in range(4):
            prior=lambda a:read("transfer_matrix_v168",f"run-5-{m}-{j}-{a}.json")
            x=read("matrix_standalone_v204",f"run-{j*2+m}.json")
            add(rows,"class",model,f'{x["order"]}/{x["seed"]}',
                dict(FOGO=prior(99),v168=prior(16),flat=prior(18),v203=x))
            fixed=lambda a:read("transfer_matrix_v169",f"run-4-{m}-{j}-{a}.json")
            y=read(here.name,f"run-{j*2+m}.json")
            add(rows,"domain",model,f'{y["order"]}/{y["seed"]}',
                dict(FOGO=fixed(99),v168=fixed(1),v169=fixed(4),v203=y))
    for j in range(2):
        a=read("matrix_signed_response_v185",f"run-{j*2+1}.json")
        b=read("matrix_task_transfer_v206",f"run-{j}.json")
        g=read("hundred_development_v181",f"run-{j*2}.json")
        assert a["rule"]=="reset" and b["rule"]=="drift"
        add(rows,"task","AlexNet",a["job"][3],dict(FOGO=g,v185=a,v203=b))
    groups=defaultdict(list)
    for r in rows:
        groups[r["setting"],r["model"],r["role"]].append(r)
    result=[]
    for (s,m,v),group in groups.items():
        assert len(group)==(2 if s=="task" else 4)
        record=dict(setting=s,model=m,role=v,n=len(group))
        record.update({k:mean(x[k] for x in group) if group[0][k] is not None else None for k in measures})
        result.append(record)
    assert len(rows)==70 and len(result)==19
    save("version-runs.csv",rows)
    save("versions.csv",result)


if __name__=="__main__":
    run()
