"""Decompose old-group errors. Each trajectory is one equally weighted observation."""
import csv
from html import escape
from pathlib import Path

colors=("#146955","#b44125","#995718","#68748a")
tags={"reference":"FOGO","path":"v169","base":"v169   /   path term off",
      "empty":"v172   /   history off","mixed":"v172   /   shuffled",
      "unsigned":"v172   /   no return","signed":"v172   /   signed"}


def barplot(folder):
    with (folder/"summary.csv").open() as f:
        rows=list(csv.DictReader(f))
    n=len(rows)
    assert n in [3,6]
    width=1280
    height=296+72*n
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
         '<title>CIFAR-10 held-out performance on the first four groups after task five</title>',
         '<rect width="100%" height="100%" fill="white"/>',
         '<g font-family="Arial, Helvetica, sans-serif" style="font-variant-numeric:tabular-nums">']

    def text(x,y,msg,size=20,color="#182b3e",weight="normal",anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{escape(msg)}</text>')

    def rect(x,y,w,h,c):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    text(35,51,"Where do old examples go after the last task?",34,weight="bold")
    text(35,88,"CIFAR-10   /   ResNet-18 + DER++   /   Training holdout   /   Two seeds   /   Old groups 1–4 only",21,"#435d74")
    labels=["Correct in 10 classes","Overtaken by group 5","Overtaken by another old group","Wrong within pair"]
    for color,label,x in zip(colors,labels,[36,321,604,1006],strict=True):
        rect(x,123,17,17,color)
        text(x+26,138,label,19)
    x0=292
    scale=9.4
    for i in range(6):
        x=x0+20*i*scale
        text(x,185,str(20*i)+"%",17,"#5a7187",anchor="middle")
        rect(x,194,1,72*n,"#d4dee6")
    for i,row in enumerate(rows):
        vals=[float(row[k]) for k in ["full","current","old"]]+[100-float(row["within"])]
        assert min(vals)>=0 and abs(sum(vals)-100)<1e-5
        y=203+72*i
        text(35,y+32,tags[row["rule"]],21,weight="bold")
        x=x0
        for z,c in zip(vals,colors,strict=True):
            w=z*scale
            rect(x,y,w,50,c)
            if w>=36:
                text(x+w/2,y+32,f"{z:.1f}",19 if w>=46 else 15,"white","bold","middle")
            elif w>=12:
                text(x+w/2,y+45,f"{z:.0f}",13,"white","bold","middle")
            x+=w
    y=225+72*n
    text(35,y,"Group ID is used only for the error breakdown. Both orange segments count examples that were correct within their pair.",19,"#435d74")
    text(35,y+32,"Bars show percentages. Very small segments may be unlabeled. Full precision is available in summary.csv.",18,"#435d74")
    svg.append("</g></svg>")
    (folder/"partition.svg").write_text("\n".join(svg)+"\n")


if __name__=="__main__":
    barplot(Path(__file__).resolve().parent/"results")
