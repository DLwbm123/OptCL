"""Compare the six paired AP effects without treating orders as independent seeds."""
from pathlib import Path
from xml.etree import ElementTree
from html import escape
from math import ceil
import csv

out=Path(__file__).resolve().parent/"results"


def main():
    with (out/"pairs.csv").open() as f:
        scores={(r["left"],r["right"],int(r["order"]),int(r["seed"])):float(r["ap"])
                for r in csv.DictReader(f)}
    cols=[("response","continuous","相对连续 Adam"),("response","fogo","相对 FOGO"),
          ("continuous","restart","连续 Adam 减逐域重置 Adam")]
    limit=max(1,ceil(max(abs(scores[x,y,o,s])for x,y,_ in cols for o in range(3)for s in range(2))))
    buf=['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="610" viewBox="0 0 1200 610" '
         'font-family="Arial, PingFang SC, Noto Sans CJK SC, sans-serif">',
         '<title>Office-Home 各种域序和种子的差值</title>']
    ink,muted="#142F43","#506779"
    def rect(x,y,w,h,c,r=0):
        buf.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" rx="{r}"/>')
    def text(x,y,v,size=16,c=ink,anchor="start",weight=400):
        buf.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" text-anchor="{anchor}" '
                   f'font-weight="{weight}">{escape(str(v))}</text>')
    rect(0,0,1200,610,"white")
    text(34,47,"ResponseAdam 与两种对照的六组配对结果",29,weight=650)
    text(34,82,"Office-Home  224 像素    /    预训练 ResNet-18    /    无回放    /    终点 AP 差值，单位为百分点",17,muted)
    rect(30,108,1140,48,"#E9F0F5",6)
    text(44,139,"域序  /  种子",17,weight=600)
    for i in range(6):
        y=217+i*47
        if i%2: rect(30,y-23,1140,45,"#F5F8FA")
        text(44,y+6,f"{i//2}       /       {i%2}",17,muted)
    rect(30,480,1140,48,"#E9F0F5",6)
    text(44,510,"六组均值",17,weight=600)
    for j,(x,y,name) in enumerate(cols):
        left=176+332*j
        center=left+111
        text(left+143,139,name,17,ink,"middle",600)
        for z in (-limit,0,limit):
            xx=center+z*111/limit
            text(xx,182,str(z).replace("-","−"),14,muted,"middle")
            rect(xx,191,1.4,331,"#91ABBC" if not z else "#E1EBF1")
        values=[scores[x,y,o,s]for o in range(3)for s in range(2)]
        for i,v in enumerate(values+[sum(values)/6]):
            yy=217+47*i if i<6 else 504
            w=111*abs(v)/limit
            c="#006E66" if v>=0 else "#B04027"
            rect(center-(w if v<0 else 0),yy-6,w,12,c,2)
            text(left+290,yy+6,f"{v:+.2f}".replace("-","−"),17,c,"end",650)
    text(34,560,"前两列均为 ResponseAdam 减对应方法。第三列只改变普通 Adam 的状态是否跨域延续。",16,muted)
    text(34,586,"每种域序有两颗种子。各域序复用图像和种子，六组差值按描述性结果解读。",16,muted)
    buf.append("</svg>")
    doc="\n".join(buf)+"\n"
    ElementTree.fromstring(doc)
    (out/"effects.svg").write_text(doc)


if __name__=="__main__":
    main()
