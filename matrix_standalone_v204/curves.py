"""Descriptive plots for complete streams. No role in the paired decision."""
from html import escape
from statistics import mean
from analyze import out, read, reference_row, save


def pools():
    decision=read(out/"decision.json")
    mode=decision["rule"]
    streams=[]
    for i in range(8):
        r=read(out/f"run-{i}.json")
        m,j,order,seed=r["job"]
        for role,x in ((mode,r),("FOGO",reference_row(m,j))):
            for t,s in enumerate(x["stages"],1):
                a=[c/5 for c in s["seen"]]
                w=[c/5 for c in s["within"]]
                old=mean(a[:-1]) if t>1 else None
                inside=mean(w[:-1]) if t>1 else None
                latest=mean(g[-1]/5 for g in s["groups"][:-1]) if t>1 else None
                streams.append(dict(model=r["model"],order=order,seed=seed,role=role,t=t,
                                    learn=a[-1],all_seen=mean(a),old=old,inside=inside,
                                    gap=inside-old if t>1 else None,latest=latest))
    assert len(streams)==160
    save(out,"trajectory",streams)
    return streams,mode


def draw():
    rows,mode=pools()
    canvas=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1170 642" width="1170" height="642" role="img" aria-labelledby="title desc">',
            '<title id="title">CIFAR-100 without replay across two architectures</title>',
            '<desc id="desc">Each point averages two class orders crossed with two seeds. Old-group accuracy excludes the newest group. Absolute accuracy is plotted from zero to one hundred percent.</desc>',
            '<rect width="1170" height="642" rx="14" fill="#fcfcfb"/>',
            '<g font-family="Arial,Helvetica,sans-serif" fill="#182c3d">']
    add=canvas.append

    def text(x,y,label,size=15,weight=400,anchor="start",color="#182c3d"):
        add(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{escape(str(label))}</text>')

    def line(x1,y1,x2,y2,col,width=1):
        add(f'<path d="M{x1},{y1} L{x2},{y2}" stroke="{col}" stroke-width="{width}"/>')

    text(34,38,"CIFAR-100  /  Ten tasks without replay",25,700)
    text(34,64,"Development split   ·   2 class orders × 2 seeds   ·   No task ID at inference",16,400,color="#51677a")
    colors={mode:"#087c70","FOGO":"#af4f23"}
    for role,x in ((mode,782),("FOGO",986)):
        line(x,41,x+35,41,colors[role],3)
        if role=="FOGO":
            add(f'<rect x="{x+14}" y="37" width="8" height="8" fill="{colors[role]}"/>')
        else:
            add(f'<circle cx="{x+18}" cy="41" r="4.5" fill="{colors[role]}"/>')
        text(x+47,47,"v203  /  "+mode if role==mode else role,17,700,color=colors[role])
    line(32,84,1138,84,"#cbd5dc")
    metrics=[("learn","New group (%)"),("old","Previous groups (%)"),("all_seen","All seen classes (%)")]
    for m,(model,label) in enumerate([("cnn","ResNet-18"),("transformer","DeiT-Tiny")]):
        top=142+225*m
        text(27,top+83,label,18,700)
        for col,(key,head) in enumerate(metrics):
            x0=173+333*col
            if m==0:
                text(x0+129,117,head,17,700,"middle")
            xy=lambda t,v:(x0+29*(t-1),top+1.55*(100-v))
            for y in (0,25,50,75,100):
                x,h=xy(1,y)
                line(x0,h,x0+261,h,"#dfe6e9")
                text(x-10,h+5,y,13,400,"end","#51677a")
            for j in range(1,11):
                text(xy(j,0)[0],top+176,j,13,400,"middle","#51677a")
            for role,color in reversed(list(colors.items())):
                coords=[]
                for j in range(2 if key=="old" else 1,11):
                    v=[r[key] for r in rows if (r["model"],r["role"],r["t"])==(model,role,j)]
                    assert len(v)==4 and all(0<=z<=100 for z in v)
                    coords.append(xy(j,mean(v)))
                points=" ".join(f"{x:.2f},{h:.2f}" for x,h in coords)
                style=' stroke-dasharray="8 4"' if role=="FOGO" else ""
                add(f'<polyline points="{points}" stroke="{color}" stroke-width="2.8" fill="none"{style}/>')
                for x,h in coords:
                    if role=="FOGO":
                        add(f'<rect x="{x-3.4}" y="{h-3.4:.2f}" width="6.8" height="6.8" fill="{color}"/>')
                    else:
                        add(f'<circle cx="{x}" cy="{h:.2f}" r="3.8" fill="{color}" stroke="#fff" stroke-width="1"/>')
    text(640,578,"Tasks completed",16,600,"middle")
    line(32,593,1138,593,"#cbd5dc")
    text(33,621,"Each step adds 10 classes. Training uses only the new classes. The last point in the right column gives final AP.",16,400,color="#51677a")
    add("</g></svg>")
    (out/"trajectory.svg").write_text("\n".join(canvas)+"\n")


if __name__=="__main__":
    draw()
