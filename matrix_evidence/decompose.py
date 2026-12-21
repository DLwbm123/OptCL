"""Account for every point of a matched AP change on fixed groups."""
from csv import DictReader, DictWriter
from html import escape
from math import isclose
from pathlib import Path

here = Path(__file__).resolve().parent
columns = ("setting","model","order","seed","version","rule")
series = [
    ("current_only", "cnn", "无回放 CIFAR-100　·　ResNet-18　·　逐行约束"),
    ("current_only", "transformer", "无回放 CIFAR-100　·　DeiT-Tiny　·　逐行约束"),
    ("external_DER++", "cnn", "外接 DER++ 的 CIFAR-10　·　ResNet-18　·　行差转向"),
    ("PACS", None, "无回放 PACS　·　固定七类　·　逐行约束"),
]
arms = {
    "current_only": ({(276,"bounded_rows"),(279,"bounded_rows"),(288,"bounded_rows")},
                     {(257,"pressure"),(265,"context_pressure"),(288,"context_pressure")}),
    "external_DER++": ({(274,"contrast_gram"),(294,"contrast_gram"),(297,"turn")},
                       {(230,"split"),(243,"split"),(297,"split")}),
    "PACS": ({(284,"bounded_rows")},{(255,"dual")}),
}


def rows():
    def key(d):
        return tuple(d[k] for k in columns)

    with (here/"runs.csv").open() as f:
        indexed = {key(r): r for r in DictReader(f)}
    with (here/"transitions.csv").open() as f:
        items = list(DictReader(f))
    pairs = {}
    for d in items:
        if d["setting"] not in arms:
            continue
        for j,choices in enumerate(arms[d["setting"]]):
            if (int(d["version"]),d["rule"]) in choices:
                t = pairs.setdefault(key(d)[:4],{})
                assert j not in t and indexed[key(d)]["diagnostic_only"]=="0"
                t[j] = dict(d,**indexed[key(d)])
    for (setting,model,order,seed),pair in sorted(pairs.items()):
        a,b = pair[0],pair[1]
        def diff(k):
            return float(a[k])-float(b[k])
        n = int(a["old_tasks"])+1
        assert n==int(b["old_tasks"])+1
        ratio=(n-1)/n
        components = dict(initial=ratio*diff("entry"),next= -ratio*diff("immediate"),
                          later= -ratio*diff("later"),last=diff("last")/n)
        assert isclose(sum(components.values()),diff("ap"),abs_tol=4.e-6)
        yield dict(setting=setting,model=model,order=order,seed=seed,base=b["version"],variant=a["version"],
                   base_ap=float(b["ap"]),variant_ap=float(a["ap"]),delta=diff("ap"),**components,
                   old_delta=diff("old"),learn_delta=diff("learn"),last_delta=diff("last"))


def draw(data):
    # One horizontal scale for the four contributions. The final AP gap is printed separately.
    w=1200
    groups=[]
    for setting,model,title in series:
        group=[r for r in data if r["setting"]==setting and (not model or r["model"]==model)]
        if group:
            groups.append((title,group))
    h=156+sum(51+43*len(v) for _,v in groups)+104
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">',
           '<title>同流提前学到的和后来留住的分别贡献多少</title>',
           '<desc>每行的四项按任务数加权，相加为终点 AP 差。绿色为正，橙色为负。</desc>',
           '<rect width="100%" height="100%" fill="#ffffff"/>',
           '<g font-family="Arial, PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#173350">']
    def text(x,y,value,size=16,weight=400,anchor="start",fill="#173350"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{fill}">{escape(value)}</text>')
    def rect(x,y,a,b,color):
        parts.append(f'<rect x="{x:.2f}" y="{y}" width="{a:.2f}" height="{b}" fill="{color}" rx="2"/>')
    def color(v):
        return "#057563" if v>.005 else "#b24a20" if v<-.005 else "#647688"
    def signed(v):
        return f"{v:+.2f}".replace("-","−") if abs(v)>=.005 else "0.00"
    text(32,43,"终点 AP 的变化来自哪里",28,650)
    text(32,78,"同模型、同顺序、同种子的逐对差值，单位为百分点。正值表示对终点有利。",17,fill="#4f657d")
    keys=("initial","next","later","last")
    step=56/max(.05,max(abs(r[k]) for r in data for k in keys))
    rect(26,100,w-52,43,"#e9eff6")
    text(40,128,"顺序 / 种子",16,600)
    for i,label in enumerate(("旧组首学","首次切换少丢分","后续少丢分","末组表现")):
        text(305+i*190,128,label,16,600,"middle")
    text(1064,128,"AP 变化",16,600,"middle")
    y=151
    for heading,grp in groups:
        text(36,y+30,heading,17,650)
        y+=46
        for i,r in enumerate(grp):
            if not i%2:
                rect(26,y,w-52,42,"#f6f8fa")
            tag=r["order"]+" / "+r["seed"]
            if r["setting"]=="external_DER++":
                tag="固定 / "+r["seed"]
            if r["setting"]=="PACS":
                tag="ResNet-18" if r["model"]=="cnn" else "DeiT-Tiny"
            text(40,y+27,tag)
            for j,k in enumerate(keys):
                v=r[k]
                center=273+j*190
                width=abs(v)*step
                rect(center if v>0 else center-width,y+15,width,12,color(v))
                rect(center-.5,y+9,1,24,"#95a5b4")
                text(center+118,y+27,signed(v),16,500,"end",color(v))
            text(1126,y+28,signed(r["delta"]),20,700,"end",color(r["delta"]))
            y+=43
        y+=5
    rect(27,y+9,w-54,1,"#c5d2dd")
    text(32,y+40,"四项均已按任务数加权。旧组首学和两段保留各占旧组权重，末组占一个任务的权重。",16,fill="#4f657d")
    text(32,y+70,"按来源表精度验算，图中保留两位小数后相加可能有尾差。PACS 固定顺序 2 和种子 494101。",16,fill="#4f657d")
    parts.append("</g></svg>")
    (here/"contribution.svg").write_text("\n".join(parts)+"\n",encoding="utf-8")


if __name__=="__main__":
    data=list(rows())
    with (here/"contribution.csv").open("w",newline="") as f:
        w=DictWriter(f,fieldnames=list(data[0]),lineterminator="\n")
        w.writeheader()
        w.writerows({k:round(v,6) if isinstance(v,float) else v for k,v in d.items()} for d in data)
    draw(data)
    print(len(data),"paired endpoint decompositions checked")
