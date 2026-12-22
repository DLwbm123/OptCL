"""Old-task decomposition for the streams with a matching external reference."""
import csv
from math import isclose
from statistics import mean
from fixed import folder,root,read,write


def logged(version,number):
    file,=root.glob(f"*_v{version}/results/run-{number}.json")
    return file


def reference(r):
    seed=int(r["seed"])
    model=int(r["model"]=="transformer")
    v=int(r["ref_version"])
    if v in (220,221):
        i=2*(seed-(73621 if v==220 else 83101))
        assert i in (0,2)
    elif v==217:
        i=16+model+2*(seed-495101)
    else:
        assert v==169
        hits=[p for p in root.glob(f"*_v169/results/run-4-{model}-*-99.json")
              if (read(p)["order"],read(p)["seed"])==(int(r["order"]),seed)]
        p,=hits
        return p
    return logged(v,i)


def number(s,j):
    if "grid" in s:
        c=s["grid"][j]
        assert c["task"]==j+1
        return c["hits"],c["n"],c["within"]
    return s["hits"][j],s["total"][j],s["within"][j] if "within" in s else None


def decomposition(run):
    stages=run["stages"]
    n=len(stages)
    groups=[]
    for j in range(n-1):
        row={}
        sizes=set()
        for k,t in (("initial",j),("next",j+1),("final",n-1)):
            hits,b,within=number(stages[t],j)
            assert 0<=hits<=b
            row[k]=100*hits/b
            sizes.add(b)
            if within is not None:
                assert hits<=within<=b
                row[k+"_within"]=100*within/b
                row[k+"_cross"]=100*(within-hits)/b
        assert len(sizes)==1
        for suffix in (("", "_within","_cross") if "final_within" in row else ("",)):
            sign=-1 if suffix=="_cross" else 1
            row["immediate"+suffix]=sign*(row["initial"+suffix]-row["next"+suffix])
            row["later"+suffix]=sign*(row["next"+suffix]-row["final"+suffix])
        if "final_within" in row:
            for t in ("immediate","later"):
                assert isclose(row[t],row[t+"_within"]+row[t+"_cross"],abs_tol=1e-6)
        groups.append(row)
    return {k:mean(r[k] for r in groups) for k in groups[0]}


def pairs():
    with (folder/"fixed_streams.csv").open(newline="") as f:
        streams=list(csv.DictReader(f))
    for r in streams:
        if int(r["paired"])==0:
            continue
        name=reference(r)
        ref,new=read(name),read(root/r["record"])
        assert ref["rule"]=="reference"
        if "info" in ref:
            assert new["info"]==ref["info"] and ref["job"][:4]==new["job"][:4]
            assert new["job"][3]==int(r["seed"])
        else:
            assert all(ref[k]==new[k] for k in ("model","order","seed","sequence"))
        for a,b in zip(ref["stages"],new["stages"],strict=True):
            assert (a["stage"],a["steps"])==(b["stage"],b["steps"])
            assert [number(a,j)[1] for j in range(a["stage"])]==[number(b,j)[1] for j in range(b["stage"])]
        old,chosen=decomposition(ref),decomposition(new)
        for rec,prefix in ((old,"ref_"),(chosen,"")):
            assert isclose(rec["final"],float(r[prefix+"old"]),abs_tol=2e-6)
            assert isclose(rec["immediate"]+rec["later"],float(r[prefix+"old_drop"]),abs_tol=2e-6)
        delta={k:chosen[k]-old[k] for k in chosen}
        assert isclose(delta["final"],delta["initial"]-delta["immediate"]-delta["later"],abs_tol=1e-6)
        d={k:r[k] for k in ("setting","model","order","seed","row_bound","version","row","record")}
        d["control"]=str(name.relative_to(root))
        for k,v in delta.items():
            d["ref_"+k]=old[k]
            d[k]=chosen[k]
            d["delta_"+k]=v
        if "final_within" in old:
            assert all(number(ref["stages"][-1],j)[1]==number(ref["stages"][-1],0)[1]
                       for j in range(len(ref["stages"])-1))
            # Conditional on a within-group hit. This set changes with the model.
            w0,w1=old["final_within"],chosen["final_within"]
            p0,p1=old["final"]/w0,chosen["final"]/w1
            d.update(ref_kept=100*p0,kept=100*p1,delta_kept=100*(p1-p0),
                     within_part=(w1-w0)*(p1+p0)/2,competition_part=(p1-p0)*(w1+w0)/2)
            assert isclose(delta["final"],d["within_part"]+d["competition_part"],abs_tol=1e-6)
        yield d


if __name__=="__main__":
    rows=list(pairs())
    fields=dict.fromkeys(k for r in rows for k in r)
    write("switches",[{k:r.get(k,"") for k in fields} for r in rows])
    print(len(rows),"paired records including common A and B settings")
