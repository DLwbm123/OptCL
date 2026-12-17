"""Post-hoc timing of the first accuracy drop on two different hundred-class trainers."""
from statistics import mean
from loss_flow import out,here,read,save
import csv


def breakdown(r):
    key="masked" if r["job"][0]==2 else "all"
    stages=r["stages"]
    assert len(stages)==10 and r["info"]["tests"]==[500]*10
    # Preserve the definition of loss_flow.py without feeding evaluation into training.
    acc=[s[key] for s in stages]
    for j,row in enumerate(acc):
        assert all(abs(500*v-round(500*v))<1.e-4 for v in row) and len(row)==j+1
    first=10*sum(row[-1] for row in acc)
    once=10*sum(acc[j][j]-acc[j+1][j] for j in range(9))
    rest=10*sum(acc[j+1][j]-acc[-1][j] for j in range(9))
    ap=100*mean(acc[-1])
    assert abs(first-once-rest-ap)<1.e-6
    return dict(ap=ap,learn=first,switch_loss=once,later_loss=rest,last=100*acc[-1][-1],
                first=100*acc[-1][0],initial=100*acc[0][0],old=100*mean(acc[-1][:-1]),
                steps=sum(s["steps"] for s in stages))


def run():
    assert (out/"decision.json").is_file()
    rows,summaries=[],[]
    for b,setting in ((2,"task"),(3,"class")):
        group=list(csv.DictReader((out/f"{setting}-summary.csv").open()))
        for j in (0,1):
            anchor=(b-2)*4+2*j
            archive=[("FOGO","hundred_development_v181",anchor),("uniform","hundred_development_v181",anchor+1)]
            if b==2:
                archive.extend([("v185","matrix_signed_response_v185",2*j+1),
                                ("v203","matrix_task_transfer_v206",j)])
            else:
                archive.append(("v203","matrix_gradient_profile_v203",2*j+1))
            archive.append(("v209",here.name,2*(b-2)+j))
            same=None
            for name,folder,i in archive:
                location=here.parent/folder/"results"
                if b==3 and name=="v203":
                    location=location/"aligned"
                r=read(location/f"run-{i}.json")
                if name in ("v185","v203","v209"):
                    initial=read(here.parent/"hundred_development_v181"/"results"/f"run-{anchor+1}.json")
                    q="masked" if b==2 else "all"
                    assert r["stages"][0][q]==initial["stages"][0][q]
                assert r["job"][0]==b and r["job"][3]==83101+j
                if name.startswith("v"):
                    assert r["rule"]==dict(v185="reset",v203="drift",v209="full")[name]
                if same is None:
                    same=r["info"]
                assert r["info"]==same
                row=breakdown(r)
                rows.append(dict(setting=setting,role=name,seed=r["job"][3],**row))
        for name,_,_ in archive:
            hits=[x for x in rows if x["setting"]==setting and x["role"]==name]
            assert len(hits)==2
            z={k:mean(r[k] for r in hits) for k in row}
            if name in ("FOGO","v209"):
                ref,=[r for r in group if r["role"]==("FOGO" if name=="FOGO" else "full")]
                assert all(abs(z[k]-float(ref[k]))<1.e-6 for k in ("ap","learn","old","last","first","steps"))
            summaries.append(dict(setting=setting,role=name,n=2,**z))
    save("hundred-history",summaries)
    save("hundred-history-runs",rows)


if __name__=="__main__":
    run()
