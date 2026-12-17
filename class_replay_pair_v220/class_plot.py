"""Compare model endpoints and learn-to-retain trajectories on development data."""
import csv
from html import escape
from pathlib import Path
from statistics import mean


def draw(folder,titles,arms,subtitle):
    results = folder/"results"
    def read(file):
        return list(csv.DictReader((results/(file+".csv")).open()))
    sets,stages,grid = read("runs"),read("stages"),read("matrix")
    n = max(int(x["task"]) for x in stages)
    assert n in (5,10) and len(arms)<=6
    ink,light,muted,white = "#172F45","#E6EDF3","#4B6479","#FFFFFF"
    ff = "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, Arial, sans-serif"
    w = 1280
    h = 580+len(arms)*49
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" role="img" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
           f'<title>{escape(titles[0])}</title>',f'<desc>{escape(subtitle)}</desc>']
    def box(x,y,width,height,color,r=0):
        out.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{color}" rx="{r}"/>')
    def line(x,y,a,b,color=light,stroke=1.5):
        out.append(f'<path d="M {x} {y} L {a} {b}" stroke="{color}" stroke-width="{stroke}" fill="none"/>')
    def label(x,y,value,size=17,color=ink,weight=400,anchor="middle"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-family="{ff}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(value))}</text>')
    def key(r):
        return (r.get("setting",""),r["rule"])
    def sel(table,group):
        return [r for r in table if key(r)==group]
    def avg(data,field):
        return mean(float(z[field]) for z in data)
    colors = ["#56718B","#B77C36","#164A9D","#00786D","#9C4E70","#6750A9"]
    box(0,0,w,h,"#F2F6F9")
    label(32,44,titles[0],30,ink,700,"start")
    label(32,77,subtitle,18,muted,400,"start")
    box(24,97,1232,100+len(arms)*49,white,14)
    label(42,129,"Endpoint scores (%)",20,ink,700,"start")
    label(1234,128,"Two paired streams per row",15,muted,500,"end")
    y0=176
    columns=[("AP","AP ↑"),("AF","AF ↓"),("old","Old ↑"),("last","Last ↑"),("learn","Learn ↑")]
    for j,(_,name) in enumerate(columns):
        label(351+96*j,y0,name,17,muted,650)
    label(42,y0,"Configuration",17,muted,650,"start")
    for j in range(n):
        label(782+(j+.5)*452/n,y0,f"T{j+1}",15,muted,650)
    line(42,y0+10,1234,y0+10)
    values = {}
    for group,title in arms:
        rs=sel(sets,group)
        assert len(rs)==2
        values[group] = [avg(rs,k) for k,_ in columns]
    for i,(group,title) in enumerate(arms):
        y=y0+41+49*i
        box(44,y-17,7,20,colors[i],2)
        label(62,y,title,17,ink,550,"start")
        for j,x in enumerate(values[group]):
            best=(min if j==1 else max)(v[j] for v in values.values())
            label(351+96*j,y,f"{x:.2f}",18,ink,700 if x==best else 420)
        for j in range(n):
            cells=[r for r in sel(grid,group) if int(r["step"])==n and int(r["group"])==j+1]
            assert len(cells)==2
            q=avg(cells,"joint")
            t=(q/100)**.68
            bg="#"+"".join(f"{round(a+(b-a)*t):02x}" for a,b in zip((239,245,248),(5,80,99)))
            x=782+j*452/n
            box(x,y-24,452/n-2,34,bg,4)
            label(x+226/n-1,y-2,f"{q:.1f}",14,white if t>.59 else ink,550)
    top=236+len(arms)*49
    for k,(title,field) in enumerate(zip(titles[1:],("old","learn"),strict=True)):
        left=24+k*626
        box(left,top-18,606,280,white,14)
        label(left+20,top+17,title,20,ink,650,"start")
        start=2 if k==0 else 1
        for a in range(0,101,25):
            y=top+220-1.7*a
            line(left+64,y,left+570,y)
            label(left+54,y+5,str(a),15,muted,500,"end")
        for j in range(start,n+1):
            label(left+66+(j-start)*502/(n-start),top+243,f"T{j}",14,muted,500)
        for i,(group,_) in enumerate(arms):
            series=sel(stages,group)
            points=[]
            for j in range(start,n+1):
                col=[z for z in series if int(z["task"])==j]
                assert len(col)==2
                x=left+66+(j-start)*502/(n-start)
                y=top+220-1.7*avg(col,field)
                points.append((x,y))
            xy=" ".join(f"{x:.1f},{y:.1f}" for x,y in points)
            dash=' stroke-dasharray="6 5"' if i<2 else ""
            out.append(f'<polyline points="{xy}" fill="none" stroke="{colors[i]}" stroke-width="2.6"{dash}/>')
            for x,y in points:
                out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{colors[i]}"/>')
    label(32,h-47,"T1–T"+str(n)+" show each group’s final joint accuracy. The curves show performance as groups arrive.",16,muted,500,"start")
    label(32,h-20,"Old excludes the current group. Learn averages accuracy at first acquisition. AF follows the upstream training log.",16,muted,500,"start")
    out.append("</svg>")
    (results/"profile.svg").write_text("\n".join(out)+"\n")


def draw_pair(folder,small):
    tag="paper" if small else "transfer"
    a,b=("Script","Paper replay") if small else ("Defaults","Transfer")
    title="CIFAR-10   /   Published replay settings" if small else "CIFAR-100   /   Transferred training settings"
    draw(folder,[title,"Previous groups after each task (%)","New group at acquisition (%)"],
         [(("archive","reference"),a+" · FOGO"),(("archive","rms"),a+" · Equal RMS"),
          ((tag,"reference"),b+" · FOGO"),((tag,"rms"),b+" · Equal RMS")],
         "Class-IL   /   ResNet-18 from scratch   /   DER++   /   Train-file holdout   /   No task ID at inference")


if __name__=="__main__":
    draw_pair(Path(__file__).resolve().parent,True)
