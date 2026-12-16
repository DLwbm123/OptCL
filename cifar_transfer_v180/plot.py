"""Build a paired comparison from the published aggregate rows, without libraries."""
import csv
from decimal import Decimal, ROUND_HALF_UP
from html import escape
import json
import math
from pathlib import Path
from statistics import mean


def draw(out, title, candidate, prefix=""):
    def read(key):
        with (out/(prefix+key+".csv")).open() as f:
            return list(csv.DictReader(f))
    dec = json.loads((out/(prefix+"decision.json")).read_text())
    ref, arm, delta = read("summary")
    cells = read("cells")
    n = max(int(z["task"]) for z in cells)
    assert n in (5, 10) and ref["role"] == "FOGO" and delta["role"] == "delta"
    assert dec["pairs"] == int(arm["n"]) == int(ref["n"])
    def val(x, signed=False):
        y = Decimal(str(x)).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
        return ("−" if y < 0 else "+" if signed and y > 0 else "") + str(abs(y))
    def series(which):
        values = []
        for j in range(1, n+1):
            rows = [a for a in cells if int(a["task"]) == j and int(a["stage"]) == (j if which == "learn" else n)]
            def average(tag):
                a = [float(z["accuracy"]) for z in rows if z["role"] == tag]
                assert len(a) == dec["pairs"]
                return mean(a)
            values.append(round(average(arm["role"])-average("FOGO"), 6))
        k = "learn" if which == "learn" else "ap"
        assert abs(mean(values)-float(delta[k])) < 1e-5
        return values
    new, end = series("learn"), series("end")
    ink, muted, blue = "#132f45", "#47637a", "#e8f1f8"
    green, rust = "#087564", "#b64627"
    a = ['<svg xmlns="http://www.w3.org/2000/svg" width="1360" height="780" viewBox="0 0 1360 780">',
         f'<title>{escape(title)}，{escape(candidate)} 与 FOGO 的配对比较</title>',
         '<rect width="1360" height="780" fill="white"/>',
         '<g font-family="PingFang SC, Noto Sans CJK SC, Microsoft Yahei, sans-serif">']
    def text(x,y,s,fs=21,wt=400,fill=ink,anchor="start"):
        a.append(f'<text x="{x}" y="{y}" font-size="{fs}" font-weight="{wt}" fill="{fill}" '
                 f'text-anchor="{anchor}">{escape(str(s))}</text>')
    def rect(x,y,w,h,color):
        a.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{color}"/>')
    def line(x,y,x1,y1,color="#ccd8e0",width=1):
        a.append(f'<line x1="{x}" y1="{y}" x2="{x1}" y2="{y1}" stroke="{color}" stroke-width="{width}"/>')
    text(38,53,title,34,700)
    split = "官方测试集" if dec["kind"] == "formal" else "训练集留出"
    text(39,94,f"{split}   /   相同种子配对   /   {dec['pairs']} 对中 {dec['ap_wins']} 对 AP 提高   /   表内为均值 ± 样本标准差",20,450,muted)
    rect(32,120,1296,49,blue)
    fields = ["ap","af","old","learn","last"]
    cols = [305, 535, 765, 990, 1213]
    text(49,152,"优化器",21,700)
    for x, label in zip(cols, ["最终 AP ↑","遗忘 AF ↓", "旧组终点 ↑","新组首学 ↑","末组终点 ↑"]):
        text(x,152,label,21,700,ink,"middle")
    for k, (label, r) in enumerate([("FOGO",ref),(candidate,arm),("配对差",delta)]):
        y = 207+55*k
        if k==2:
            rect(32,y-37,1296,54,"#f4f7f9")
        text(49,y,label,20,650 if k else 500)
        for x,key in zip(cols,fields):
            t = float(r[key])
            v = val(t,k==2) + " ± " + val(r[key+"_sd"])
            color = ink
            if k==2 and abs(t) >= .005:
                color = green if (t>0) == (key!="af") else rust
            text(x,y,v,21,600 if k else 400,color,"middle")
    line(32,334,1328,334)
    text(38,385, "每组相对 FOGO 的正确率变化",26,700)
    text(38,418,"浅色为刚学完时，深色为整条序列结束时。所有组使用同一纵轴。",19,400,muted)
    text(1320,413,"绿条提高     橙条下降",18,500,muted,"end")
    lo = math.floor(min(0,*new,*end))
    hi = math.ceil(max(0,*new,*end))
    span = max(hi-lo,1)
    y0 = 466 + 177*hi/span
    line(55,y0,1310,y0,"#798f9e",1.4)
    text(36,y0+6,"0",17,500,muted,"middle")
    slot = 1250/n
    width = min(61.,slot*.39)
    for j,(l,r) in enumerate(zip(new,end)):
        mid = 58+(j+.5)*slot
        for i,v in enumerate((l,r)):
            c = mid + (i-.5)*(width+6)
            length = abs(v)*177/span
            y = y0-length if v>=0 else y0
            light = "#8fcfc1" if v>=0 else "#edaf9a"
            dark = green if v>=0 else rust
            rect(c-width/2,y,width,length,light if i==0 else dark)
            text(c,y-8 if v>=0 else y+length+20,val(v,True),16 if n==10 else 19,550,dark,"middle")
        text(mid,696,"第 "+str(j+1)+" 组",18,500,muted,"middle")
    line(32,714,1328,714)
    note = "AF 取旧组的任务终点峰值减最终值。" if "Task-IL" in dec["benchmark"] else "AF 沿用上游训练循环。"
    text(38,751,"准确率以 % 表示，遗忘和差值以百分点表示。配对差为"+candidate+"减 FOGO。"+note,18,400,muted)
    a.extend(["</g>","</svg>"])
    (out/(prefix+"comparison.svg")).write_text("\n".join(a)+"\n")


if __name__ == "__main__":
    draw(Path(__file__).resolve().parent/"results","CIFAR-10   五组类增量   ·   ResNet-18 与 DER++","统一步幅")
