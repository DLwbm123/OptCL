"""Unique paired rows from six studies. Read only completed, scored development trajectories."""
from collections import OrderedDict
from decimal import Decimal, ROUND_HALF_UP
from html import escape
from pathlib import Path
from statistics import mean, stdev
import csv
import json

here = Path(__file__).resolve().parent
root = here.parent
folders = {220:here, 221:root/"class_transfer_pair_v221",222:root/"matrix_output_span_v222",
           223:root/"class_transform_probe_v223",224:root/"class_ten_radius_v224",
           225:root/"class_hundred_radius_v225"}
groups = OrderedDict([
    ("ten",("CIFAR-10", "5 × 2 classes   /   paper replay settings   /   DER++ 200", [220,224])),
    ("hundred",("CIFAR-100", "10 × 10 classes   /   no augmentation   /   transferred settings   /   DER++ 500", [221,225,222])),
    ("transform",("CIFAR-100", "diagnostic only   /   random crop and flip   /   transferred settings   /   DER++ 500", [223]))
])
aliases = {"reference":"FOGO","half":"Spectral · 0.0001","rms":"Spectral · 0.0002",
           "double":"Spectral · 0.0004","scalar":"Historical axis · scalar","span":"Historical axis · span"}


def load(path):
    return json.loads(path.read_text())


def get_group(key):
    dataset,info,experiments = groups[key]
    table = {}
    verify = {}
    for i in experiments:
        folder = folders[i]
        assert (folder/"results"/"decision.json").exists()
        cfg = load(folder/"plan.json")
        assert cfg["frozen"] and len(cfg["jobs"])==4
        for k,job in enumerate(cfg["jobs"]):
            path = folder/"results"/f"run-{k}.json"
            item = load(path)
            assert item["job"]==job and item["rule"]==cfg["rules"][k]
            name,seed = item["rule"],job[3]
            assert (name=="reference")==(job[-1]==0)
            stages = item["stages"]
            n = len(stages)
            assert n==(5 if key=="ten" else 10)
            steps = sum(s["steps"] for s in stages)
            assert steps==(7100 if n==5 else 18000)
            assert item["info"]==verify.setdefault(seed,item["info"])
            assert (key=="transform")==("transform" in item)
            for task,stage in enumerate(stages,1):
                assert stage["stage"]==task and len(stage["grid"])==task
                for idx,cell in enumerate(stage["grid"],1):
                    assert cell["task"]==idx and cell["n"]==5000//n
                    assert 0<=cell["hits"]<=cell["within"]<=cell["n"]
                    assert cell["cross"]==cell["within"]-cell["hits"]
                    if n==10:
                        assert sum(cell["predicted"])==cell["n"]
            end = stages[-1]
            scores = [100*x["hits"]/x["n"] for x in end["grid"]]
            learn = [100*s["grid"][-1]["hits"]/s["grid"][-1]["n"] for s in stages]
            ap = mean(scores)
            assert max(abs(x-100*y) for x,y in zip(scores,end["all"],strict=True))<1.e-6
            assert abs(ap-100*item["metrics"]["cl/avg_acc"])<1.e-6
            af = 100*item["metrics"]["cl/forgetting"]
            assert abs(af-100*end["af"])<1.e-6
            within = mean(100*x["within"]/x["n"] for x in end["grid"][:-1])
            old = mean(scores[:-1])
            r = dict(group=key,rule=name,seed=seed,source=str(path.relative_to(root)),steps=steps,
                     AP=ap,AF=af,old=old,learn=mean(learn),last=scores[-1],
                     within=within,cross=within-old,early=mean(scores[:n//2]))
            if n==10:
                r["predict_latest"]=mean(100*x["predicted"][-1]/x["n"] for x in end["grid"][:-1])
            assert (name,seed) not in table
            table[name,seed] = r
    seeds = sorted(verify)
    assert len(seeds)==2
    for (name,seed),row in table.items():
        for metric in ("AP","AF","old","learn","last"):
            row["delta_"+metric] = row[metric]-table["reference",seed][metric]
    summary = []
    for name in aliases:
        if (name,seeds[0]) not in table:
            continue
        runs = [table[name,s] for s in seeds]
        gain = [v["delta_AP"] for v in runs]
        cols = ["AP","AF","old","learn","last","within","cross","early",
                "delta_AF","delta_old","delta_learn","delta_last"]
        if "predict_latest" in runs[0]:
            cols.append("predict_latest")
        summary.append(dict(group=key,rule=name,n=2,
                            **{q:mean(v[q] for v in runs) for q in cols},
                            AP_sd=stdev(v["AP"] for v in runs),AF_sd=stdev(v["AF"] for v in runs),
                            delta_AP=mean(gain),delta_low=min(gain),delta_high=max(gain),
                            wins=sum(v>0 for v in gain)))
    assert len(summary)==2*len(experiments)
    return summary,list(table.values())


def num(x):
    return str(Decimal(str(round(x,9))).quantize(Decimal(".01"),rounding=ROUND_HALF_UP))


def render(summary,target):
    w = 1320
    h = 223+sum(66+48*len(r) for r in summary.values())
    white,ink,muted,grid,accent = "#FFFFFF","#182E43","#415B71","#DDE7F0","#006653"
    font = "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, Arial, sans-serif"
    v = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" role="img">',
         "<title>CIFAR class-incremental development results</title>",
         "<desc>Two paired seeds. The augmented CIFAR-100 block is a separate sensitivity check.</desc>"]
    def label(x,y,s,size=19,bold=False,c=ink,align="middle"):
        v.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 440}" '
                 f'text-anchor="{align}" fill="{c}" font-family="{font}">{escape(str(s))}</text>')
    def box(x,y,a,b,c,rad=0):
        v.append(f'<rect x="{x}" y="{y}" width="{a}" height="{b}" fill="{c}" rx="{rad}"/>')
    box(0,0,w,h,white)
    label(34,46,"CIFAR class-incremental learning",32,True,align="start")
    label(34,80,"Two paired seeds   /   Training-file holdout   /   ResNet-18 from scratch   /   All classes compete   /   DER++ replay",19,False,muted,"start")
    x = [35,390,598,765,902,1022,1143,1254]
    box(24,100,w-48,45,"#E2ECF7",6)
    for i,title in enumerate(["Optimizer","AP (%) ↑","AF (pp) ↓","Old (%)","Learn (%)","Last (%)","Δ AP","Wins"]):
        label(x[i],129,title,18,True,ink,"start" if not i else "middle")
    y=152
    for group,entries in summary.items():
        dataset,text,_ = groups[group]
        box(24,y,w-48,42,"#F8F0E2" if group=="transform" else "#EEF4F9",5)
        label(35,y+28,dataset,20,True,ink,"start")
        label(206,y+28,text,17,False,muted,"start")
        y+=47
        peak = max(t["AP"] for t in entries)
        low = min(t["AF"] for t in entries)
        for r in entries:
            first = abs(r["AP"]-peak)<1.e-8
            lowest = abs(r["AF"]-low)<1.e-8
            ref = r["rule"]=="reference"
            if first:
                box(24,y,w-48,47,"#E8F5F0",4)
            label(35,y+31,aliases[r["rule"]],19,first,accent if first else ink,"start")
            label(x[1],y+31,f'{num(r["AP"])} ± {num(r["AP_sd"])}',19,first,accent if first else ink)
            label(x[2],y+31,f'{num(r["AF"])} ± {num(r["AF_sd"])}',19,lowest,accent if lowest else ink)
            for j,k in enumerate(("old","learn","last"),3):
                label(x[j],y+31,num(r[k]))
            sign = "+" if r["delta_AP"]>0 else ""
            label(x[6],y+31,"—" if ref else sign+num(r["delta_AP"]),19,first)
            label(x[7],y+31,"—" if ref else str(r["wins"])+"/2",19)
            y+=48
            box(32,y-1,w-64,1,grid)
        y+=19
    label(34,y+9,"AP and AF show mean ± sample SD. Changes in AP and wins are relative to the FOGO row within each block.",16,False,muted,"start")
    label(34,y+35,"Old excludes the last group. Learn is acquisition accuracy averaged over groups. Bold marks highest AP and lowest AF.",16,False,muted,"start")
    v.append("</svg>")
    target.write_text("\n".join(v)+"\n")


def write(name,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (here/"results"/(name+".csv")).open("w",newline="") as f:
        writer=csv.DictWriter(f,fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows([{k:round(v,7) if type(v)==float else v for k,v in row.items()} for row in rows])


def main():
    tables,flat,allrows = {},[],[]
    for key in groups:
        tbl,rs = get_group(key)
        tables[key]=tbl
        flat.extend(tbl)
        allrows.extend(rs)
    assert len({r["source"] for r in allrows})==len(allrows)==24
    assert sum(r["steps"] for r in allrows)==344800
    write("class-comparison",flat)
    write("class-streams",allrows)
    render(tables,here/"results"/"class-comparison.svg")
    for r in flat:
        print(r["group"],r["rule"],*[round(r[k],3) for k in ("AP","AF","old","learn","last","delta_AP","wins")])


if __name__=="__main__":
    main()
