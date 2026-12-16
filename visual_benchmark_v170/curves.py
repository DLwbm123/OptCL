"""Mean test accuracy on the same first floor(T/2) groups at every later endpoint."""
import csv
import html
from statistics import mean,stdev
from analyze import bench,modes,out,keys,save


def curves():
    tasks=list(csv.DictReader((out/"tasks.csv").open()))
    streams=list(csv.DictReader((out/"streams.csv").open()))
    pairs={int(r["pair"]):r for r in csv.DictReader((out/"retention-paired.csv").open())
           if r["cohort"]=="early"}
    matrix={(int(r["row"]),int(r["stage"]),int(r["task"])):100*int(r["hits"])/int(r["total"])
            for r in tasks}
    records=[]
    panels=[]
    for b,m in keys:
        rows=[r for r in streams if r["bench"]==bench[b] and r["method"]==modes[m]]
        if not rows:
            continue
        t=(4,5,10,10)[b]
        h=t//2
        ids=[int(r["row"]) for r in rows if r["optimizer"]=="FOGO"]
        assert 2*len(ids)==len(rows)
        series=[]
        for k in range(h,t+1):
            vals=[[mean(matrix[i+a,k,j] for j in range(1,h+1)) for i in ids] for a in (0,1)]
            differences=[y-x for x,y in zip(*vals,strict=True)]
            if k==t:
                assert all(abs(d-float(pairs[i//2]["end"]))<1e-5 for i,d in zip(ids,differences,strict=True))
            entry=dict(bench=bench[b],method=modes[m],early=h,stage=k,n=len(ids),
                       reference=mean(vals[0]),candidate=mean(vals[1]),gap=mean(differences),
                       paired_sd=stdev(differences) if len(ids)>1 else "")
            series.append(entry)
            records.append(entry)
        panels.append((b,m,series))
    save("early",records)
    if len(panels)==7:
        render(panels)


def render(panels):
    ink="#122f46"
    teal="#007266"
    orange="#aa4f12"
    muted="#4d6578"
    art=['<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="t d" viewBox="0 0 1520 902">',
         '<title id="t">Retention of the earliest groups</title>',
         '<desc id="d">Each panel follows the same first two domains or groups, or the first five groups of CIFAR-100. Upper panels span 80 to 100 percent. Lower panels span 0 to 100 percent.</desc>',
         '<rect width="1520" height="902" fill="white"/>','<g font-family="Arial,Helvetica,sans-serif">']
    put=art.append
    def txt(x,y,s,size=17,c=ink,bold=False,anchor="start"):
        put(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" text-anchor="{anchor}" font-weight="{700 if bold else 400}">{html.escape(str(s))}</text>')
    def line(x,y,X,Y,c,w=1,dash=False):
        style=' stroke-dasharray="8 5"' if dash else ''
        put(f'<path d="M{x} {y}L{X} {Y}" stroke="{c}" stroke-width="{w}"{style}/>')
    def mark(x,y,c,j):
        if j:
            put(f'<circle cx="{x}" cy="{y}" r="5" fill="{c}" stroke="white" stroke-width="1.2"/>')
        else:
            put(f'<rect x="{x-5}" y="{y-5}" width="10" height="10" fill="white" stroke="{c}" stroke-width="2"/>')
    txt(35,49,"How much of the earliest tasks survives?",32,ink,True)
    txt(35,84,"Mean accuracy (%) on a fixed set of tasks. Each point follows training on the task below it.",20,muted)
    for j,(name,c) in enumerate((("FOGO",orange),("v169",teal))):
        x=1196+155*j
        line(x,46,x+52,46,c,3,not j)
        mark(x+26,46,c,j)
        txt(x+65,53,name,20,c,True)
    for y,label in [(110,"PACS  /  first two domains in each order     ·     80–100% scale"),
                    (483,"CIFAR  /  first two groups for CIFAR-10 and first five for CIFAR-100     ·     0–100% scale")]:
        put(f'<rect x="32" y="{y}" width="1456" height="40" fill="#e7eff6"/>')
        txt(48,y+27,label,19,ink,True)
    for i,(b,m,seq) in enumerate(panels):
        row=bool(b)
        w=1456/(3 if row else 4)
        left=32+(i-4 if row else i)*w
        top=538 if row else 165
        title=["No replay","ER","EWC","DER++"][m] if not row else bench[b]+(" *" if b==3 else "")
        txt(left+16,top+23,title,21,ink,True)
        n=seq[0]["n"]
        txt(left+w-22,top+22,f"{n} pair"+("s" if n>1 else ""),17,muted,False,"end")
        x0,x1=left+57,left+w-32
        y0,y1=top+52,top+231
        lo=0 if row else 80
        X=lambda k:x0+(x1-x0)*k/(len(seq)-1)
        Y=lambda a:y1-(a-lo)/(100-lo)*(y1-y0)
        for val in range(lo,101,25 if row else 5):
            y=Y(val)
            line(x0,y,x1,y,"#d1dee7")
            txt(x0-11,y+5,val,15,muted,False,"end")
        for k,step in enumerate(seq):
            txt(X(k),y1+24,"T"+str(step["stage"]),16,muted,False,"middle")
        for j,(field,c,tag) in enumerate((("reference",orange,"FOGO"),("candidate",teal,"v169"))):
            vals=[r[field] for r in seq]
            assert min(vals)>=lo and max(vals)<=100
            for k,v in enumerate(vals[1:],1):
                line(X(k-1),Y(vals[k-1]),X(k),Y(v),c,3,not j)
            for k,v in enumerate(vals):
                mark(X(k),Y(v),c,j)
            txt(left+18+j*(w*.46),y1+61,f"{tag}   {vals[-1]:.2f}%",18,c,True)
    line(32,851,1488,851,ink,1.5)
    txt(35,881,"Labels below each plot give final accuracy on the fixed cohort.  * The CIFAR-100 class-incremental setup is a reconstruction.",18,muted)
    put("</g></svg>")
    (out/"early.svg").write_text("\n".join(art)+"\n")


if __name__=="__main__":
    curves()
