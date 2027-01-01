"""Use exact counts for all paired AP effects and their acquisition/retention decomposition."""
import csv
from fractions import Fraction as F
from html import escape
from pathlib import Path
from statistics import mean
from xml.etree.ElementTree import fromstring

here=Path(__file__).resolve().parent
datasets={"PACS":"matrix_alignment_v379","Office-Home":"matrix_independent_v380"}


def paired(label,base):
    root=here.parent/datasets[label]/"results"
    with (root/"counts.csv").open() as f:
        acc={(int(r["order"]),int(r["seed"]),r["rule"],int(r["stage"]),int(r["position"])):
             100*F(int(r["hits"]),int(r["n"])) for r in csv.DictReader(f)}
    assert len(acc)==240
    def one(o,s,k):
        acq=[acc[o,s,k,i,i]for i in range(1,5)]
        final=[acc[o,s,k,4,i]for i in range(1,5)]
        keep=sum(final[:3])-sum(acq[:3])
        assert mean(final)==mean(acq)+keep/4
        return mean(final),mean(acq),keep/4
    rows=[]
    for o in range(3):
        for s in range(2):
            u=one(o,s,"response")
            v=one(o,s,base)
            ap,acq,ret=[a-b for a,b in zip(u,v)]
            assert ap==acq+ret
            rows.append(dict(dataset=label,reference=base,order=o,seed=s,
                             delta_ap=ap,acquisition=acq,retention=ret))
    with (root/"contrasts.csv").open() as f:
        reported=next(r for r in csv.DictReader(f) if r["left"]=="response"
                      and r["right"]==base and r["block"]=="all")
    assert abs(float(mean(r["delta_ap"]for r in rows))-float(reported["ap"]))<1.e-10
    return rows


def number(x):
    return f"{float(x):+.2f}".replace("-","−")


def render(pairs):
    ink="#162E43"
    mute="#4B6277"
    teal="#04796B"
    red="#B64730"
    b=['<svg xmlns="http://www.w3.org/2000/svg" width="1250" height="616" viewBox="0 0 1250 616" '
       'font-family="Arial, PingFang SC, Noto Sans CJK SC, sans-serif" role="img">',
       '<title>ResponseAdam 相对连续 Adam 与 FOGO 的跨域 AP 差及分解</title>']
    def text(x,y,s,size=17,c=ink,w=400,anchor="start"):
        b.append(f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}" '
                 f'font-weight="{w}" text-anchor="{anchor}">{escape(s)}</text>')
    def rect(x,y,w,h,c):
        b.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
    def dot(x,y,c,solid):
        b.append(f'<circle cx="{x}" cy="{y}" r="4.3" stroke="{c}" stroke-width="2.5" '
                 f'fill="{c if solid else "white"}"/>')
    rect(0,0,1250,616,"white")
    text(34,47,"ResponseAdam 的 AP 差来自首学还是旧域保持？",29,ink,700)
    text(35,83,"224 像素   /   预训练 ResNet-18   /   无回放   /   本方法减对应对照，单位为百分点",17,mute)
    dot(944,77,mute,True)
    text(960,83,"种子 0",16,mute)
    dot(1046,77,mute,False)
    text(1062,83,"种子 1",16,mute)
    rect(30,108,1190,46,"#EAF1F6")
    text(46,137,"数据集",17,ink,650)
    text(212,137,"每行三组域序的 AP 差",17,ink,650)
    for x,t in [(879,"平均 ΔAP"),(1042,"首学贡献"),(1197,"保持贡献")]:
        text(x,137,t,17,ink,650,"end")
    for j,(base,label) in enumerate([("continuous","相对连续 Adam"),("fogo","相对 FOGO")]):
        top=186+172*j
        text(45,top,label,18,ink,700)
        low,high=(-1,14) if not j else (-3,8)
        ticks=(-1,0,3,6,9,12,14) if not j else (-3,-2,0,2,4,6,8)
        def pos(x):
            return 230+505*(float(x)-low)/(high-low)
        rect(30,top+19,1190,64,"#F6F9FB")
        for z in ticks:
            px=pos(z)
            text(px,top,str(z).replace("-","−"),14,mute,400,"middle")
            rect(px,top+12,2 if not z else 1,133,"#73899C" if not z else "#D9E3EC")
        for k,ds in enumerate(datasets):
            y=top+52+62*k
            text(46,y+6,ds,19,ink,600)
            rows=pairs[base,ds]
            assert all(low<r["delta_ap"]<high for r in rows)
            for o in range(3):
                ys=y+(o-1)*17
                xs=[pos(r["delta_ap"]) for r in rows if r["order"]==o]
                rect(min(xs),ys-1,abs(xs[0]-xs[1]),2,"#94A8BA")
                text(205,ys+4,str(o),12,mute,400,"middle")
                for s,px in enumerate(xs):
                    dot(px,ys+(-4 if s==0 else 4) if abs(xs[0]-xs[1])<10 else ys,
                        teal if px>pos(0) else red,s==0)
            for x,col in [(879,"delta_ap"),(1042,"acquisition"),(1197,"retention")]:
                v=mean(r[col] for r in rows)
                text(x,y+7,number(v),22,teal if v>0 else red,700 if col=="delta_ap" else 500,"end")
    rect(32,521,1186,1,"#CBDAE5")
    text(35,554,"每个数据集从上到下为域序 0、1、2，线段连接同一域序的两颗种子。两组横轴范围不同。",16,mute)
    text(35,585,"平均 ΔAP = 首学差 − 0.75 × 旧域净降差。各列独立舍入。PACS 参与过开发，Office-Home 为冻结后的新数据。",16,mute)
    b.append("</svg>")
    doc="\n".join(b)+"\n"
    fromstring(doc)
    (here/"transfer.svg").write_text(doc)


def main():
    pairs={(b,ds):paired(ds,b)for b in ("continuous","fogo")for ds in datasets}
    render(pairs)
    with (here/"transfer.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(next(iter(pairs.values()))[0]),lineterminator="\n")
        w.writeheader()
        for rows in pairs.values():
            for r in rows:
                w.writerow({k:float(v)if isinstance(v,F)else v for k,v in r.items()})


if __name__=="__main__":
    main()
