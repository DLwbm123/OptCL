"""Aggregate only identical development streams. Never select the best run per cell."""
import csv
from pathlib import Path
from statistics import mean
from collections import defaultdict

folder=Path(__file__).resolve().parent
cohorts={
    "external_DER++":{
        "split":{(230,"split"),(243,"split"),(297,"split")},
        "turn":{(274,"contrast_gram"),(294,"contrast_gram"),(297,"turn")},
        "orthogonal":{(296,"turn_control"),(307,"turn_control"),(297,"control")},
        "matched":{(243,"both"),(297,"both")},
        "endpoint":{(234,"endpoint"),(275,"endpoint")},
        "length":{(234,"length"),(275,"length")},
        "none":{(230,"none"),(275,"none")},
        "affine":{(306,"chart"),(325,"chart")},
        "zero":{(326,"axis_zero")},
        "constant":{(326,"axis_constant")},
        "FOGO":{(220,"FOGO")},
    },
    "external_DER++_100":{
        "FOGO":{(221,"FOGO")},
        "path":{(226,"path")},
        "dual":{(259,"dual")},
        "original":{(270,"context_pressure")},
    },
    "current_only":{
        "original":{(257,"pressure"),(265,"context_pressure"),(288,"context_pressure")},
        "rows":{(276,"bounded_rows"),(279,"bounded_rows"),(288,"bounded_rows")},
        "moment":{(314,"opposed_moments"),(319,"opposed_moments")},
        "reverse":{(318,"opposite")},
        "restore":{(217,"restore")},
        "FOGO":{(217,"FOGO")},
    },
    "PACS":{
        "original":{(255,"dual"),(267,"context_pressure")},
        "v209":{(210,"v209")},
        "FOGO":{(169,"FOGO")},
        "rows":{(284,"bounded_rows")},
        "turn":{(295,"contrast_gram")},
    },
}
pairs={
    "external_DER++":[("split",x) for x in ("FOGO","endpoint","length","none","matched")]
                     +[("turn",x) for x in ("split","orthogonal","matched","FOGO")]
                     +[("orthogonal","split"),("matched","FOGO")]
                     +[("affine",x) for x in ("split","orthogonal","matched","FOGO","zero","constant")],
    "external_DER++_100":[("path","FOGO"),("dual","FOGO"),("dual","path"),
                          ("original","FOGO"),("original","path"),("original","dual")],
    "current_only":[("rows","original"),("rows","restore"),("rows","FOGO"),
                    ("original","restore"),("original","FOGO"),("moment","rows"),
                    ("moment","original"),("moment","reverse")],
    "PACS":[("original","v209"),("original","FOGO"),("rows","original"),("turn","original")],
}
metrics=("ap","old","af","learn","last","old_drop")
tol=1.e-5


def match(records):
    indexed=defaultdict(dict)
    for r in records:
        setting=r["setting"]
        if int(r["diagnostic_only"]) or setting not in cohorts:
            continue
        for name,keys in cohorts[setting].items():
            if (int(r["version"]),r["rule"]) not in keys:
                continue
            key=setting,r["model"],r["order"],r["seed"]
            assert name not in indexed[key],(key,name)
            indexed[key][name]=r
    for (setting,model,order,seed),rows in sorted(indexed.items()):
        for candidate,base in pairs[setting]:
            if candidate not in rows or base not in rows:
                continue
            x,y=rows[candidate],rows[base]
            pairset="initial"
            if setting=="external_DER++" and int(seed) in (73624,73625):
                pairset="additional"
            if setting=="current_only" and (order,seed) in (("6561","495102"),("6562","495101")):
                pairset="additional"
            if setting=="PACS" and (order,seed)!=("2","494101"):
                pairset="additional"
            data=dict(setting=setting,model=model,candidate=candidate,base=base,
                      pairset=pairset,order=order,seed=seed,
                      variant_id=x["version"],reference_id=y["version"])
            for k in metrics:
                data["ref_"+k]=float(y[k])
                data["new_"+k]=float(x[k])
                data["delta_"+k]=float(x[k])-float(y[k])
            yield data


def aggregate(effects):
    grouped=defaultdict(list)
    for row in effects:
        for part in ("all",row["pairset"]):
            key=tuple(row[k] for k in ("setting","model","candidate","base"))+(part,)
            grouped[key].append(row)
    for key,sample in grouped.items():
        if key[-1]!="all" and len(sample)==len(grouped[(*key[:-1],"all")]):
            continue
        r=dict(zip(("setting","model","candidate","base","pairset"),key,strict=True))
        assert len({(row["order"],row["seed"]) for row in sample})==len(sample)
        r["pairs"]=len(sample)
        for m in metrics:
            a=[row["delta_"+m] for row in sample]
            smaller=m in ("af","old_drop")
            r["ref_"+m]=mean(row["ref_"+m] for row in sample)
            r["new_"+m]=mean(row["new_"+m] for row in sample)
            r["delta_"+m]=mean(a)
            r["improved_"+m]=sum(d < -tol if smaller else d > tol for d in a)
            r["min_delta_"+m]=min(a)
            r["max_delta_"+m]=max(a)
        yield r


def write(name,rows):
    with open(folder/name,"w",newline="") as f:
        writer=csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k:round(v,6) if isinstance(v,float) else v for k,v in row.items()})


if __name__=="__main__":
    with open(folder/"runs.csv",newline="") as f:
        effects=list(match(csv.DictReader(f)))
    totals=list(aggregate(effects))
    write("repeated_pairs.csv",effects)
    write("repeated.csv",totals)
    print(len(effects),"contrasts,",len(totals),"summaries, including separate additional streams")
