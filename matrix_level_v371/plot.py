"""Render a descriptive cross-round overview using matched development flows only."""
import csv
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree as ET
from html import escape

here=Path(__file__).resolve().parent
out=here/"results"
keys=("transformer","cnn","mixed")
cols=[(g,v)for g in keys for v in (("ap",)if g=="mixed" else ("ap","old","last"))]
setup=[
    ("matrix_validation_v365", [("adam","Adam"),("window","v364  快速回拉")]),
    ("matrix_motion_v366", [("small","强度 0.1"),("weak","强度 0.3"),("quadrature","五步等增量"),
                           ("length","等修正范数"),("segment","区间参考")]),
    ("matrix_pulse_v369", [("flat","固定增益"),("late","延迟 20 步"),("pulse_reset","实时重设"),
                          ("pulse","实时调节")]),
    ("matrix_level_v371", [("origin","响应"),("memory","响应  +  匹配"),("increment","位移"),("level","位移  +  匹配")])
]


def compare():
    seen={}
    entries=[]
    for folder,names in setup:
        with (here.parent/folder/"results"/"runs.csv").open() as f:
            runs=list(csv.DictReader(f))
        for a,_ in [("none","")]+names:
            for g in keys:
                result={(int(r["seed"]),int(r["order"])):r for r in runs if r["group"]==g and r["arm"]==a}
                assert len(result)==(5 if g=="mixed" else 10)
                if a=="none" and (g,a)in seen:
                    assert set(seen[g,a])==set(result)
                    assert all(float(result[k]["ap"])==float(seen[g,a][k]["ap"]) for k in result)
                seen[g,a]=result
        for a,name in names:
            entry=dict(version=folder[-3:],arm=a,label=name)
            for g,metric in cols:
                x=seen[g,a]
                base=seen[g,"none"]
                assert set(x)==set(base)
                entry[g+"_"+metric]=mean(float(x[k][metric])-float(base[k][metric])for k in base)
            entries.append(entry)
    with (out/"overview.csv").open("w",newline="")as f:
        writer=csv.DictWriter(f,fieldnames=list(entries[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(entries)
    return entries


def plot(entries):
    ink="#163345"
    light="#506676"
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="864" viewBox="0 0 1180 864" font-family="Arial, PingFang SC, Noto Sans CJK SC, sans-serif">']
    def rect(x,y,w,h,c,r=0):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>')
    def txt(x,y,t,pt=17,c=ink,a="start",b=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{pt}" fill="{c}" font-weight="{b}" text-anchor="{a}">{escape(t)}</text>')
    def shade(v):
        w=min(abs(v)/4.,1)
        end=(158,223,208)if v>=0 else (250,181,159)
        return "#"+"".join(f"{round(248+(v-248)*w):02x}" for v in end)
    rect(0,0,1180,864,"#FFFFFF")
    txt(32,45,"保护旧域时，末域和混合训练发生了什么？",27,ink,b=650)
    txt(32,79,"PACS 开发集  /  同一批 5 颗种子  /  相对无历史修正的均差，单位为百分点",17,light)
    centers=[339,455,571,705,821,937,1080]
    for label,x,w in [("DeiT-Tiny",455,344),("ResNet-18",821,344),("混合",1080,124)]:
        rect(x-w/2,105,w,34,"#E6EFF4",5)
        txt(x,128,label,17,ink,"middle",650)
    txt(34,164,"版本",15,light)
    txt(106,164,"配置",15,light)
    for x,t in zip(centers,["AP","旧域","末域"]*2+["DeiT AP"]):
        txt(x,164,t,15,light,"middle")
    y=181
    prev=None
    for row in entries:
        if prev!=row["version"]:
            if prev:
                y+=9
            prev=row["version"]
            txt(33,y+23,"v"+prev,15,light,b=600)
        txt(106,y+23,row["label"],16,ink,b=650 if row["arm"]=="level" else 400)
        for x,(g,m) in zip(centers,cols):
            val=row[g+"_"+m]
            rect(x-56,y,112,33,shade(val),4)
            txt(x,y+23,f"{val:+.2f}".replace("-","−"),17,ink,"middle",550)
        y+=37
    assert y<775
    rect(33,790,18,12,shade(3.),2)
    txt(59,802,"高于无历史修正",15,light)
    rect(212,790,18,12,shade(-3.),2)
    txt(238,802,"低于无历史修正",15,light)
    txt(33,837,"顺序训练为正逆序平均，旧域为前三域终点均值。另列平稳混合终点。色深随差值增大，4 点以上用同一深度。",15,light)
    svg.append("</svg>")
    doc="\n".join(svg)
    ET.fromstring(doc)
    (out/"overview.svg").write_text(doc+"\n")


if __name__=="__main__":
    plot(compare())
