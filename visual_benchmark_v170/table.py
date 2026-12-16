"""Rebuild the benchmark table from paired aggregates using only the Python standard library."""
import csv
import html
from pathlib import Path

out=Path(__file__).resolve().parent/"results"
read=lambda name:list(csv.DictReader((out/(name+".csv")).open()))


def render():
    rows=read("summary")
    groups=list(zip(rows[::2],rows[1::2],strict=True))
    draw(groups)
    finished=[g for g in groups if g[0]["bench"] in ("PACS","CIFAR-10")]
    if len(finished)==5 and sum(int(a["n"]) for a,_ in finished)==29:
        draw(finished,short=True)


def draw(groups,short=False):
    height=(271 if short else 303)+len(groups)*112
    ink="#182a3f"
    gray="#47617b"
    green="#00634e"
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title desc" viewBox="0 0 1560 {height}">',
         '<title id="title">Paired continual vision benchmarks</title>',
         '<desc id="desc">Each experiment compares FOGO and the same selected matrix update, using complete pairs only.</desc>',
         f'<rect width="1560" height="{height}" fill="white"/>',
         '<g font-family="Arial,Helvetica,sans-serif">']
    put=svg.append

    def txt(x,y,s,sz=19,c=ink,bold=False,align="start"):
        w=700 if bold else 400
        put(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{sz}" font-weight="{w}" fill="{c}">{html.escape(str(s))}</text>')

    def line(y,c,width=1):
        put(f'<path d="M36 {y}H1524" stroke="{c}" stroke-width="{width}"/>')
    txt(36,56,"PACS and CIFAR-10  /  matched optimizer comparisons" if short else
        "Continual vision  /  matched optimizer comparisons",34,ink,True)
    total=sum(int(r["n"]) for r,_ in groups)
    txt(36,91,f"{total} complete pairs out of {29 if short else 38}   ·   mean ± sample SD   ·   bold indicates a better paired mean within a setting",19,gray)
    put('<rect x="36" y="111" width="1488" height="51" fill="#e5eff7"/>')
    columns=[(52,"Benchmark"),(336,"CL"),(450,"Optimizer"),(620,"Pairs"),(738,"AP (%) ↑"),
             (937,"AF (pt) ↓"),(1100,"Old ↑"),(1208,"Last ↑"),(1334,"Time (m)"),(1463,"State (MB)")]
    for j,(x,label) in enumerate(columns):
        txt(x,144,label,19,ink,True,"start" if j<3 else "middle")
    line(111,ink,2)
    for k,(first,second) in enumerate(groups):
        top=162+k*112
        assert first["bench"]==second["bench"] and first["method"]==second["method"]
        assert first["optimizer"]=="FOGO" and second["optimizer"]=="v169"
        put(f'<rect x="438" y="{top+56}" width="1086" height="50" fill="#edf7f2"/>')
        line(top,"#a9bac8")
        dataset=first["bench"].split(" ")[0]
        mode="Domain-IL" if dataset=="PACS" else "Task-IL" if first["bench"].endswith("Task-IL") else "Class-IL"
        arch="AlexNet-5" if mode=="Task-IL" else "ResNet-18"
        if first["bench"]=="CIFAR-100 Class-IL":
            arch+="  ·  reconstruction *"
        txt(52,top+48,dataset+"  ·  "+mode,19,ink,True)
        txt(52,top+75,arch,16,gray)
        txt(336,top+62,first["method"],18)
        for idx,(row,other) in enumerate([(first,second),(second,first)]):
            y=top+34+idx*54
            txt(450,y,row["optimizer"],19,green if idx else ink,True)
            txt(620,y,row["n"],18,gray,False,"middle")
            for j,key in enumerate(["ap","af","old","last","minutes","state_mb"]):
                v,q=float(row[key]),float(other[key])
                wins=(q-v if key=="af" else v-q)>.000001 and j<4
                val=f"{v:.2f}"
                if j<2 and int(row["n"])>1:
                    val+=f' ± {float(row[key+"_sd"]):.2f}'
                txt(columns[j+4][0],y,val,19,green if wins else ink,wins,"middle")
    y=162+len(groups)*112
    line(y,ink,2)
    if short:
        txt(36,y+35,"AP is the mean final accuracy. Old excludes the last task. AF covers three old domains on PACS and all five groups on CIFAR-10.",18,gray)
        txt(36,y+67,"PACS uses ImageNet pretraining. CIFAR-10 starts from scratch. State covers optimizer handoffs. Shared-GPU times include evaluation.",18,gray)
    else:
        txt(36,y+35,"AP averages task accuracies at the end. Old excludes the final task. Task-IL uses the known task ID and endpoint forgetting.",18,gray)
        txt(36,y+67,"AF definitions differ across datasets. State counts optimizer tensors passed between tasks. Shared-GPU times include in-loop evaluation.",18,gray)
        txt(36,y+99,"* CIFAR-100 Class-IL is supplementary. The authors did not release a dedicated launcher. See the numerical audit for retries.",18,gray)
    put("</g></svg>")
    (out/("pacs-cifar10.svg" if short else "comparison.svg")).write_text("\n".join(svg)+"\n")


if __name__=="__main__":
    render()
