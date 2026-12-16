"""Render matched first-half retention without training dependencies."""
from analyze import root,read,out,write
from statistics import mean
import csv
import html

ink="#132c40"
muted="#52687b"
style99=(99,"FOGO","#af5710","3 6")
style1=(1,"v168","#6f6499","10 5")


def extract(n):
    phase=read(root/f"phase{n}.json")
    with (out/f"cells-{n}.csv").open() as f:
        cells=list(csv.DictReader(f))
    total=int(max(int(r["stage"]) for r in cells))
    start=total//2
    candidate=phase["primary"]
    curves=[]
    for m in ["cnn","transformer"]:
        for a in [99,1,candidate]:
            for t in range(start,total+1):
                rows=[r for r in cells if r["model"]==m and int(r["arm"])==a and
                      int(r["stage"])==t and int(r["task"])<=start]
                assert len(rows)==4*start
                v={k:mean(float(s[k]) for s in rows) for k in (("acc",) if n==4 else ("acc","within","gap"))}
                curves.append(dict(model=m,arm=a,stage=t,early=start,**v))
    write(n,"retention",curves)
    return curves,candidate


def render():
    sources=[extract(n) for n in (4,5)]
    a=sources[0][1]
    assert a==sources[1][1]
    styles=[style99,style1,(a,"v169 · "+str(a),"#007664","")]
    lines=['<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title desc" viewBox="0 0 1400 900">',
           '<title id="title">Retention of the earliest tasks</title>',
           '<desc id="desc">Mean accuracy of the same early domains or class groups at each later stage, over two orders and two training seeds.</desc>',
           '<rect width="1400" height="900" fill="#ffffff"/>',
           '<g font-family="Arial,Helvetica,sans-serif">']
    emit=lines.append

    def txt(x,y,text,size=16,fill=ink,weight=400,loc="start"):
        emit(f'<text x="{x}" y="{y}" fill="{fill}" text-anchor="{loc}" font-size="{size}" font-weight="{weight}">{html.escape(text)}</text>')

    def rule(x,y,end,b,color,width=1,dash=""):
        dt=f' stroke-dasharray="{dash}"' if dash else ""
        emit(f'<line x1="{x}" y1="{y}" x2="{end}" y2="{b}" stroke="{color}" stroke-width="{width}"{dt}/>')
    txt(45,53,"How much of the first half survives?",34,ink,700)
    txt(45,86,"Fixed cohorts  /  mean accuracy (%)  /  two orders × two seeds",19,muted)
    for i,(method,name,col,dash) in enumerate(styles):
        x=818+174*i
        rule(x,52,x+41,52,col,4,dash)
        txt(x+53,59,name,19,col,700)
    for row,(data,_) in enumerate(sources):
        top=116+row*365
        stages=sorted({s["stage"] for s in data})
        low=40 if row==0 and min(r["acc"] for r in data)>42 else 0
        for j,m in enumerate(["cnn","transformer"]):
            x0=39+668*j
            x1,x2=x0+65,x0+585
            title=["PACS · first 2 domains","CIFAR-100 · first 50 classes"][row]
            title+="   /   "+["ResNet-18","DeiT-Tiny"][j]
            txt(x0,top+26,title,21,ink,700)
            yt,yb=top+56,top+271
            def y(v):
                return round(yb-(yb-yt)*(v-low)/(100-low),3)
            def x(t):
                return round(x1+(t-stages[0])*(x2-x1)/(len(stages)-1),3)
            for v in range(low,101,20):
                rule(x1,y(v),x2,y(v),"#dbe5ec")
                txt(x1-12,y(v)+5,str(v),15,muted,400,"end")
            for t in stages:
                txt(x(t),yb+24,f"T{t}",15,muted,500,"middle")
            for i,(method,name,col,dash) in enumerate(styles):
                values=[(x(r["stage"]),y(r["acc"]),r["acc"]) for r in data if r["model"]==m and r["arm"]==method]
                assert len(values)==len(stages)
                for (u,v,_),(p,q,_) in zip(values,values[1:]):
                    rule(u,v,p,q,col,3.7 if method==a else 2.7,dash)
                for u,v,_ in values:
                    fill=col if method==a else "#ffffff"
                    emit(f'<circle cx="{u}" cy="{v}" r="4.6" fill="{fill}" stroke="{col}" stroke-width="2.4"/>')
                txt(x0+12+206*i,yb+57,f"{name}   {values[-1][2]:.2f}%",17,col,700)
    rule(40,849,1354,849,"#dbe5ec")
    txt(42,879,"Development splits only. All seen labels compete. Values below each plot are the final accuracies of that cohort.",17,muted)
    emit("</g></svg>")
    (out/"retention.svg").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    render()
