"""Visualize changes in final AP by their stage of occurrence."""
import csv
from pathlib import Path
from html import escape
from decimal import Decimal, ROUND_HALF_UP

out=Path(__file__).resolve().parent/"results"


def draw():
    rows=list(csv.DictReader((out/"timing.csv").open()))
    tags=['<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="568" viewBox="0 0 1240 568">',
          '<title>Matched no-replay CIFAR-100 development streams. AP changes from v168 to v209.</title>',
          '<rect width="1240" height="568" fill="#fafaf8"/>',
          '<g font-family="Helvetica Neue, Arial, sans-serif" fill="#182e44">']

    def label(x,y,s,n=16,b=False,color="#182e44",anchor="middle"):
        tags.append(f'<text x="{x}" y="{y}" font-size="{n}" font-weight="{700 if b else 400}" '
                    f'fill="{color}" text-anchor="{anchor}">{escape(s)}</text>')

    def line(x,y,u,v,col="#dde5ea",extra=""):
        tags.append(f'<path d="M{x} {y} L{u} {v}" stroke="{col}" fill="none" {extra}/>')

    def box(x,y,w,h,fill,r=3):
        tags.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" rx="{r}"/>')

    label(30,42,"When did the accuracy gap open?",30,True,anchor="start")
    label(30,73,"CIFAR-100 development   /   10 tasks   /   4 matched streams per model   /   no replay   /   percentage points",
          17,color="#506275",anchor="start")
    for n,(model,name) in enumerate([("cnn","ResNet-18"),("transformer","DeiT-Tiny")]):
        rows_by_role={r["role"]:r for r in rows if r["phase"]=="5" and r["model"]==model}
        change=rows_by_role["v209_minus_v168"]
        start,end=[float(rows_by_role[k]["ap"]) for k in ("v168","v209")]
        diffs=[float(change["learn"]),-float(change["switch_loss"]),-float(change["later_loss"])]
        assert abs(start+sum(diffs)-end)<1.e-6
        x=25+604*n
        box(x,96,586,389,"#ffffff",12)
        label(x+22,135,name,23,True,anchor="start")
        label(x+565,134,f"AP  {end-start:+.2f} pp",20,True,color="#ae4828",anchor="end")
        def y(a):
            return 429-5.05*a
        for value in range(0,51,10):
            line(x+47,y(value),x+567,y(value))
            label(x+35,y(value)+5,str(value),13,color="#627384",anchor="end")
        before=start
        for j,title in enumerate(["v168 AP","Acquisition","Next task","Later tasks","v209 AP"]):
            cx=x+100+104*j
            if j in (0,4):
                top=start if not j else end
                s=str(Decimal(str(top)).quantize(Decimal(".01"),rounding=ROUND_HALF_UP))
                box(cx-35,y(top),70,y(0)-y(top),"#254664")
                label(cx,y(top)-9,s,17,True)
                after=top
            else:
                d=diffs[j-1]
                after=before+d
                k="#047764" if d>=0 else "#bd5029"
                box(cx-35,y(max(before,after)),70,abs(y(before)-y(after)),k,1)
                s=f'{Decimal(str(d)).quantize(Decimal(".01"),rounding=ROUND_HALF_UP):+.2f}'
                label(cx,y(max(before,after))-10,s,17,True,k)
            label(cx,461,title,15,True)
            if j!=4:
                line(cx+35,y(after),cx+69,y(after),"#6b7d8c",'stroke-dasharray="3 3"')
            before=after
    label(30,523,"The three middle bars are changes in acquisition and retention. Upward steps improve final AP.",17,True,anchor="start")
    label(30,549,"Next task measures the first transition after each group was learned. Later tasks account for the remaining transitions.",16,
          color="#506275",anchor="start")
    tags.append("</g></svg>")
    (out/"timeline.svg").write_text("\n".join(tags)+"\n")


if __name__=="__main__":
    draw()
