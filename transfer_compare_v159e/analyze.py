"""Rebuild the paired comparisons and the old/new error decomposition without a GPU."""
from pathlib import Path
from statistics import mean,stdev
import csv
import json
import math
import random

here=Path(__file__).resolve().parent
out=here/"results"


def read(p):
    return json.loads(p.read_text())


cfg=read(here/"lock.json")
reuse=here.parent/cfg["reuse"]
candidate=cfg["primary"]
ours=[candidate,*cfg["secondary"]]
arms=[*ours,*cfg["arms"]]
models=cfg["settings"]
orders=[o for o,_ in cfg["pairs"]]
eps=1.e-8
scores=("initial","old","new","avg","forget","old_within","new_within","old_cross","new_cross",
        "old_blocked","new_blocked","old_restricted","new_restricted","old_ce","new_ce")
rng=random.Random(cfg["bootstrap"]["seed"])
draws=[rng.choices(range(len(orders)),k=len(orders)) for _ in range(cfg["bootstrap"]["replicates"])]


def save(name,rows):
    with (out/(name+".csv")).open("w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def verify():
    assert cfg["frozen"] and cfg["split"]=="development"
    original=read(reuse/"lock.json")
    assert original["gate"]["primary"]==candidate
    assert cfg["pairs"]==original["pairs"] and cfg["settings"]==original["settings"]
    assert len(orders)==len(set(orders))==12
    assert sorted(x for lane in cfg["lanes"] for x in lane)==list(range(1,73))
    assert len(list(out.glob("pair-??.json")))==72
    assert len(list(out.glob("check-?.json")))==3
    for lane in range(3):
        old=read(reuse/"results"/f"pair-{lane+1:02d}.json")
        check=read(out/f"check-{lane}.json")
        assert check["passed"] and check["arm"]=="adam" and old["initial"]==check["initial"]
        assert [check[k] for k in ("i","kind","order","seed")]==[old[k] for k in ("i","kind","order","seed")]
        for stage in ("old","new"):
            assert all(old["arms"]["base"][stage][k]==v for k,v in check["panels"][stage].items())
    assert read(out/"environment.json").items()>=read(reuse/"results"/"environment.json").items()


def row(i,arm,raw):
    order,seed_key=cfg["pairs"][(i-1)//3]
    kind=models[(i-1)%3]
    assert all(raw[k]==v for k,v in (("kind",kind),("i",i),("order",order),("seed",seed_key),
                                     ("split","development")))
    p=raw["panels"] if arm in cfg["arms"] else raw["arms"][arm]
    initial=raw["initial"]["seen"]
    assert 0<=initial<=100.
    d=dict(i=i,order=order,seed=seed_key,kind=kind,arm=arm,initial=initial,
           initial_within=raw["initial"]["within"],initial_nll=raw["initial"]["nll"])
    for s in ("old","new"):
        values=p[s]
        n=values["n"]
        assert n==(300 if kind=="language" else 500)
        assert 0<=values["correct"]<=values["restricted"]<=values["within"]<=n
        assert values["correct"]<=values["cross"]<=n
        d[s]=100*values["correct"]/n
        for k in ("within","cross","restricted","outside"):
            d[s+"_"+k]=100*values[k]/n
        d[s+"_ce"]=values["ce"]
        d[s+"_blocked"]=d[s+"_within"]-d[s]
        assert 100.-d[s+"_within"]-d[s+"_cross"]+d[s]>=-eps
    d.update(avg=(d["old"]+d["new"])/2.,forget=initial-d["old"])
    assert all(math.isfinite(d[k]) for k in scores)
    return d


def collect():
    rows=[]
    resources=[]
    for i in range(1,37):
        raw=read(reuse/"results"/f"pair-{i:02d}.json")
        for arm in ours:
            rows.append(row(i,arm,raw))
        for a,arm in enumerate(cfg["arms"]):
            job=2*(i-1)+a+1
            v=read(out/f"pair-{job:02d}.json")
            assert v["job"]==job and v["arm"]==arm
            text=v["kind"]=="language"
            mode="language" if text else "vision"
            assert v["steps"]==[cfg["first_steps"][mode],cfg["steps"][mode]]
            assert (v["fit"],v["held"])==((960,240) if text else (4200,300))
            if arm=="fogo":
                assert min(v["book_bytes"])>0
            else:
                assert max(v["book_bytes"])==0
            rate=([cfg["lr"]["text"][arm]] if text else
                  ([.0005,.00005] if arm=="muon" else [.00005,.00005,.000005]))
            assert v["rates"]==[rate,rate]
            rows.append(row(i,arm,v))
            resources.append(dict(**{k:v[k] for k in ("job","i","kind","order","seed","arm","fit","held",
                                      "first_seconds","second_seconds","seconds","peak_mib")},
                t1_steps=v["steps"][0],t2_steps=v["steps"][1],
                t1_book_bytes=v["book_bytes"][0],t2_book_bytes=v["book_bytes"][1]))
    assert len(rows)==216 and len(resources)==72
    original={(int(r["i"]),r["arm"]):r for r in csv.DictReader((reuse/"results"/"paired.csv").read_text().splitlines())}
    for r in rows:
        if r["arm"] in ours:
            obs=original[r["i"],r["arm"]]
            for k in ("old","new","avg","old_cross","old_within","new_cross","new_within"):
                assert abs(float(obs[k])-r[k])<eps
    save("streams",rows)
    save("resources",resources)
    return rows


def summary(rows):
    index={(r["kind"],r["order"],r["arm"]):r for r in rows}
    assert len(index)==len(rows)
    groups={k:[k] for k in models}
    groups["vision"]=models[:2]
    estimates=[]
    details=[]
    for group,kinds in groups.items():
        for arm in arms:
            block=[index[m,o,arm] for o in orders for m in kinds]
            item=dict(group=group,arm=arm,n=len(block),orders=len(orders),
                      zero_initial=sum(r["initial"]==0. for r in block))
            for k in (*scores,"initial_within","initial_nll","old_outside","new_outside"):
                obs=[mean(index[m,o,arm][k] for m in kinds) for o in orders]
                item[k]=mean(obs)
                item[k+"_sd"]=stdev(obs)
            estimates.append(item)
        for arm in (candidate,"boundary","integer_repair","base"):
            for ref in ("muon","fogo","base","integer_repair"):
                if ref==arm:
                    continue
                for o in orders:
                    part=dict(group=group,arm=arm,reference=ref,order=o,seed=index[kinds[0],o,arm]["seed"])
                    for k in scores:
                        part[k]=mean(index[m,o,arm][k]-index[m,o,ref][k] for m in kinds)
                    assert abs(part["old"]-part["initial"]+part["forget"])<eps
                    assert abs(part["avg"]-(part["old"]+part["new"])/2)<eps
                    for s in ("old","new"):
                        assert abs(part[s]-part[s+"_within"]+part[s+"_blocked"])<eps
                    details.append(part)
    save("summary",estimates)
    save("matched",details)
    return details


def contrast(details):
    entries=[]
    for group,arm,ref in dict.fromkeys((x["group"],x["arm"],x["reference"]) for x in details):
        part=[x for x in details if x["group"]==group and x["arm"]==arm and x["reference"]==ref]
        assert [x["order"] for x in part]==orders
        for key in scores:
            y=[r[key] for r in part]
            n=len(y)
            higher=sum(v>eps for v in y)
            lower=sum(v< -eps for v in y)
            deleted=[mean(y[:j]+y[j+1:]) for j in range(n)]
            line=dict(group=group,arm=arm,reference=ref,metric=key,n=n,delta=mean(y),sd=stdev(y),
                above=higher,tied=n-higher-lower,below=lower,loo_low=min(deleted),loo_high=max(deleted))
            if arm in (candidate,"boundary") and key in ("initial","old","new","avg","forget"):
                vals=sorted(sum(y[j] for j in sample)/n for sample in draws)
                line.update(lo=vals[math.ceil(.025*len(vals))-1],hi=vals[math.ceil(.975*len(vals))-1])
            else:
                line.update(lo=None,hi=None)
            entries.append(line)
    save("contrasts",entries)


def decompose(details):
    """Separate the observed endpoint increment from the pre-existing training gap."""
    by_key={(r["group"],r["order"],r["arm"],r["reference"]):r for r in details}
    records=[]
    for group in [*models,"vision"]:
        for ref in cfg["arms"]:
            terms=[]
            for o in orders:
                overall=by_key[group,o,candidate,ref]
                before=by_key[group,o,"base",ref]
                turn=by_key[group,o,candidate,"base"]
                assert abs(turn["initial"])<eps
                for k in ("old","new","avg"):
                    assert abs(overall[k]-before[k]-turn[k])<eps
                old,new=overall["old"],overall["new"]
                terms.append(dict(initial_gap=before["initial"],base_drop_saved=-before["forget"],
                    turn_old=turn["old"],final_old=old,base_new=before["new"],turn_new=turn["new"],
                    final_new=new,base_avg=before["avg"],turn_avg=turn["avg"],final_avg=overall["avg"],
                    within_old=overall["old_within"],blocked_old=overall["old_blocked"],
                    within_new=overall["new_within"],blocked_new=overall["new_blocked"]))
            row=dict(group=group,reference=ref,n=len(terms))
            row.update({k:mean(r[k] for r in terms) for k in terms[0]})
            assert abs(row["initial_gap"]+row["base_drop_saved"]+row["turn_old"]-row["final_old"])<eps
            row["both_higher"]=sum(r["final_old"]>eps and r["final_new"]>eps for r in terms)
            row["both_lower"]=sum(r["final_old"]< -eps and r["final_new"]< -eps for r in terms)
            row["old_higher_new_lower"]=sum(r["final_old"]>eps and r["final_new"]< -eps for r in terms)
            row["old_lower_new_higher"]=sum(r["final_old"]< -eps and r["final_new"]>eps for r in terms)
            row["any_tie"]=sum(min(abs(r["final_old"]),abs(r["final_new"]))<=eps for r in terms)
            counts=("both_higher","both_lower","old_higher_new_lower","old_lower_new_higher","any_tie")
            assert sum(row[k] for k in counts)==len(orders)
            records.append(row)
    save("components",records)


def main():
    verify()
    rows=collect()
    details=summary(rows)
    contrast(details)
    decompose(details)
    print("72 new reference streams, 3 implementation checks and 36 fixed endpoints, 12 matched orders per model")


if __name__=="__main__":
    main()
