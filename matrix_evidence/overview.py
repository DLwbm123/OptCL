"""Render the same fixed candidate in every setting. No selection by performance."""
from pathlib import Path
import csv
from statistics import mean
from math import isclose
from html import escape

here=Path(__file__).resolve().parent
panels=[
    ("external_DER++","cnn","CIFAR-10","ResNet-18 · DER++"),
    ("current_only","cnn","CIFAR-100","ResNet-18 · 无回放"),
    ("current_only","transformer","CIFAR-100","DeiT-Tiny · 无回放"),
    ("PACS","cnn","PACS","ResNet-18 · 无回放"),
    ("PACS","transformer","PACS","DeiT-Tiny · 无回放"),
]


def read(name):
    with (here/name).open(newline="") as f:
        return list(csv.DictReader(f))


def audit():
    results=[]
    records=read("fixed_streams.csv")
    grouped=read("fixed_fogo.csv")
    phases=read("switches.csv")
    selected=[]
    for setting,model,data,arch in panels:
        def take(rows):
            return [r for r in rows if (r["setting"],r["model"],r["row_bound"])==(setting,model,"0")]
        a,=take(grouped)
        rows=[r for r in take(records) if r["paired"]=="1"]
        transitions=take(phases)
        assert len(rows)==int(a["pairs"])==len(transitions)
        assert set(x["record"] for x in rows)==set(x["record"] for x in transitions)
        for k in ("ref_ap","ap","delta_ap","delta_old","delta_learn","delta_last","delta_old_drop"):
            assert isclose(float(a[k]),mean(float(r[k]) for r in rows),abs_tol=2e-6)
        for r in transitions:
            assert isclose(float(r["delta_initial"])-float(r["delta_immediate"])-float(r["delta_later"]),
                           float(r["delta_final"]),abs_tol=3.e-6)
        selected.extend(rows)
        results.append((data,arch,a))
    def passed(x):
        return (float(x["delta_ap"])>0 and float(x["delta_old"])>0 and
                float(x["delta_af"])<0 and float(x["delta_old_drop"])<0 and
                min(float(x["delta_learn"]),float(x["delta_last"]))>=-2.500001)
    totals=(len(selected),sum(float(x["delta_ap"])>0. for x in selected),
            sum(float(x["delta_old_drop"])<0. for x in selected),
            sum(min(float(x["delta_learn"]),float(x["delta_last"]))>=-2.500001 for x in selected),
            sum(passed(x) for x in selected))
    assert totals==(14,13,9,8,3),totals
    print("streams / higher AP / lower net drop / both acquisition limits / joint",totals)
    return results


def draw(rows):
    ink,muted,ours,ref,risk="#172F43","#496277","#00776D","#788EA5","#AC431E"
    items=['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="535" viewBox="0 0 1120 535" role="img">',
           '<title>相同训练器上的固定配置 A 与 FOGO</title>',
           '<desc>各行显示终点 AP 及全组首学与旧组净下降的变化，图表的文字数据见同页表格。</desc>',
           '<rect width="1120" height="535" rx="14" fill="#F8FAFC"/>',
           '<g font-family="Arial, PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif">']
    def text(x,y,s,size=18,color=ink,weight=400,anchor="start"):
        items.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(s)}</text>')
    def line(x,y,u,v,color,width=1):
        items.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{color}" stroke-width="{width}"/>')
    def dot(x,y,color):
        items.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{color}" stroke="white" stroke-width="1"/>')
    text(32,42,"同一套优化器设置，14 条开发配对",27,ink,700)
    dot(790,34,ref)
    text(804,40,"FOGO",18,muted,600)
    dot(911,34,ours)
    text(925,40,"当前配置 A",18,ours,600)
    text(32,76,"每行按相同模型、顺序与训练种子配对后取均值。终点 AP 越高越好，旧组净下降越小越好。",17,muted)
    headers=((32,"数据与模型"),(261,"AP 胜数"),(475,"终点 AP（%）"),(723,"ΔAP"),(865,"Δ首学"),(1015,"Δ旧组净下降"))
    for x,label in headers:
        text(x,119,label,17,ink,600,"middle" if x>32 else "start")
    for t in (0,25,50,75,100):
        x=323+3.12*t
        line(x,141,x,465,"#DCE6EE")
        text(x,484,str(t),14,muted,400,"middle")
    for i,(data,arch,r) in enumerate(rows):
        y=166+i*66
        line(32,y-32,1088,y-32,"#DFE8EF")
        text(32,y-1,data,19,ink,600)
        text(32,y+21,arch,16,muted)
        text(261,y+7,r["higher_ap"]+" / "+r["pairs"],18,ink,600,"middle")
        a,b=float(r["ref_ap"]),float(r["ap"])
        x1,x2=323+3.12*a,323+3.12*b
        line(x1,y,x2,y,"#99BDBB",4)
        dot(x1,y,ref)
        dot(x2,y,ours)
        text(x1-4,y-11,f"{a:.2f}",16,muted,600,"end")
        text(x2+4,y+22,f"{b:.2f}",16,ours,600,"start")
        for x,key,sign in [(723,"delta_ap",1),(865,"delta_learn",1),(1015,"delta_old_drop",-1)]:
            v=float(r[key])
            text(x,y+7,f"{v:+.2f}".replace("-","−"),21,ours if sign*v>=0 else risk,650,"middle")
    text(32,516,"Δ 为 A 减 FOGO，单位为百分点。绿色为有利变化，橙色为代价。不同流程之间不直接排名。",16,muted)
    items.extend(["</g>","</svg>"])
    (here/"overview.svg").write_text("\n".join(items)+"\n")


if __name__=="__main__":
    draw(audit())
