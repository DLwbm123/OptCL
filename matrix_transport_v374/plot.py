"""Plot per-block mean contraction and activation frequency without selecting seeds."""
import json
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree
from html import escape

here=Path(__file__).resolve().parent
out=here/"results"
names=["照片 → 素描 → 绘画 → 卡通","卡通 → 绘画 → 素描 → 照片",
       "绘画 → 照片 → 卡通 → 素描","素描 → 卡通 → 照片 → 绘画","四域统一打乱"]


def make():
    p=json.loads((here/"plan.json").read_text())
    paths={}
    for i,job in enumerate(p["jobs"]):
        m,o,s,arm=job
        if arm!="transport":
            continue
        z=json.loads((out/f"run-{i}.json").read_text())
        assert z["job"]==job
        cuts=[r["tick"] for r in z["stages"][:-1]]if o>=0 else []
        x=paths.setdefault((m,o),(cuts,[]))
        assert x[0]==cuts
        x[1].append(z["diagnostics"]["trace"])
    ink="#162f42"
    gray="#4f6574"
    teal="#067b73"
    orange="#cb571d"
    buf=['<svg xmlns="http://www.w3.org/2000/svg" width="1250" height="888" viewBox="0 0 1250 888" font-family="Arial, PingFang SC, Noto Sans CJK SC, sans-serif">']
    def rect(x,y,w,h,c):
        buf.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
    def text(x,y,v,size=15,c=ink,anchor="start",weight=400):
        buf.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" text-anchor="{anchor}" font-weight="{weight}">{escape(str(v))}</text>')
    def line(x,y,x1,y1,c,w=1,dash=""):
        buf.append(f'<path d="M {x} {y} L {x1} {y1}" stroke="{c}" stroke-width="{w}" {dash}/>')
    origin=301
    def at(t):
        return origin+t
    rect(0,0,1250,888,"white")
    text(29,47,"梯度分布变化后的历史保护强度",28,ink,weight=650)
    text(30,79,"PACS 开发流   /   每行平均 8 颗种子   /   各行采用相同的 0–100% 标度",16,gray)
    line(32,111,60,111,teal,4)
    text(72,116,"实际收缩迹占满额的比例",16)
    rect(333,99,5,16,orange)
    text(354,116,"五步块中触发的种子比例",16)
    line(646,97,646,117,ink,1.5,'stroke-dasharray="3 3"')
    text(660,116,"真实域切换，仅作图时标注",16)
    for j,(m,title)in enumerate((("transformer","DeiT-Tiny"),("cnn","ResNet-18"))):
        sy=139+342*j
        rect(28,sy,1194,35,"#e9f1f5")
        text(42,sy+24,title,18,ink,weight=650)
        text(1154,sy+23,"平均占比",15,gray,"middle")
        for tick in (0,100,200,300,400,500,600,700,780):
            text(at(tick),sy+22,tick,14,gray,"middle")
        for k,order in enumerate((0,1,2,3,-1)):
            ybase=sy+88+k*60
            text(42,ybase-17,names[k],15,ink)
            cuts,obs=paths[m,order]
            assert len(obs)==8
            steps=750 if order<0 else 780
            assert all(len(z)==(steps-40)//5 for z in obs)
            rect(origin,ybase-47,steps,47,"#f4f7f8")
            line(origin,ybase,at(steps),ybase,"#c9d3dc")
            for cut in cuts:
                line(at(cut),ybase-47,at(cut),ybase,ink,1.2,'stroke-dasharray="3 3"')
            pts=[f"{at(40)},{ybase}"]
            means=[]
            for i,group in enumerate(zip(*obs,strict=True)):
                x=at(i*5+45)
                y=mean(z[2]for z in group)
                means.append(y)
                freq=mean(int(z[1]>0)for z in group)
                if freq>0:
                    rect(x-1.5,round(ybase-47*freq,2),3,round(47*freq,2),orange)
                pts.append(f"{x},{ybase-47*y:.2f}")
            buf.append(f'<polyline points="{" ".join(pts)}" stroke="{teal}" stroke-width="2.4" fill="none"/>')
            text(1154,ybase-17,f"{100*mean(means):.1f}%",17,teal,"middle",600)
    text(30,860,"横轴是参数更新步数。第 45 步起每 5 步修正，混合流在 750 步结束。收缩迹反映权重分配，不能直接换算成准确率。",15,gray)
    buf.append("</svg>")
    doc="\n".join(buf)
    ElementTree.fromstring(doc)
    (out/"transport.svg").write_text(doc+"\n")


if __name__=="__main__":
    make()
