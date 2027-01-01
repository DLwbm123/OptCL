"""Two-view grid of all fixed operating points on the development holdout."""
from html import escape
from pathlib import Path
from xml.etree import ElementTree
import csv
import json

out=Path(__file__).resolve().parent/"results"


def main():
    with (out/"grid.csv").open() as f:
        grid={(t["model"],t["group"],t["arm"],t["view"],int(t["rate"])):float(t["ap"])
              for t in csv.DictReader(f) if t["part"]=="decision"}
    choices=json.loads((out/"selection.json").read_text())["choices"]
    selected={(r["model"],r["arm"],r["view"]):r["rate"] for r in choices
              if r["constraint"]!="any" and r["source"]=="seq"}
    assert len(selected)==12
    view_names={"raw":"原权重","ema100":"EMA 100","ema300":"EMA 300"}
    buf=['<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="982" viewBox="0 0 1240 982" '
         'font-family="Arial, PingFang SC, Noto Sans CJK SC, sans-serif">',
         '<title>两种优化器的学习率与权重平均对照</title>']
    ink,muted,teal,blue="#152F42","#496275","#056B60","#315383"
    def rect(x,y,w,h,c,r=0,edge="none"):
        buf.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}" '
                   f'stroke="{edge}" stroke-width="2.5"/>')
    def text(x,y,s,size=16,c=ink,weight=400,align="start"):
        buf.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{c}" '
                   f'text-anchor="{align}">{escape(s)}</text>')
    rect(0,0,1240,982,"white")
    text(36,49,"学习率和权重平均如何影响四域终点准确率",30,weight=650)
    text(36,83,"PACS 开发留出集   /   每格为 8 颗训练种子均值，单位为 %   /   顺序流先对四种顺序取平均",17,muted)
    for col,(m,model) in enumerate([("transformer","DeiT-Tiny"),("cnn","ResNet-18")]):
        for row,(group,group_name) in enumerate([("all","顺序训练"),("mixed","四域混合")]):
            x,y=34+col*602,115+row*386
            rect(x,y,570,42,"#ECF2F6",6)
            text(x+14,y+28,model+"  ·  "+group_name,20,ink,650)
            text(x+14,y+73,"优化器 / 评估参数",15,muted)
            for j,label in enumerate(("0.000015","0.00005","0.00015")):
                text(x+241+128*j,y+73,label,16,muted,500,"middle")
            for a,arm in enumerate(("adam","identity")):
                color=blue if a==0 else teal
                for k,view in enumerate(view_names):
                    yy=y+87+a*142+k*44
                    text(x+10,yy+26,("Adam" if not a else "RA")+"  ·  "+view_names[view],17,color,550)
                    for j,l in enumerate((1,0,2)):
                        xx=x+182+j*128
                        pick=selected[m,arm,view]==l
                        rect(xx,yy,118,38,"#EFF4FD" if not a else "#E5F5F1",6,color if pick else "none")
                        text(xx+59,yy+26,f"{grid[m,group,arm,view,l]:.2f}",18,ink,650 if pick else 400,"middle")
    text(36,913,"RA 为 ResponseAdam。边框标记每行在顺序校准集上选定的学习率，混合行沿用这一选择。",17,ink,550)
    text(36,949,"三种读出共享同一条训练轨迹。平均权重只用于评估，任何一格的报告成绩都不参与选择。",16,muted)
    buf.append("</svg>")
    doc="\n".join(buf)+"\n"
    ElementTree.fromstring(doc)
    (out/"grid.svg").write_text(doc)


if __name__=="__main__":
    main()
