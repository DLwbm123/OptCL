"""Render both frozen readouts from the verified summary. Requires reportlab and Poppler."""
from pathlib import Path
import csv
import subprocess
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

DEST = Path(__file__).resolve().parent / "results"
HEADS = ("within","raw")
COLUMNS = ("mib","minutes","acc","af")
LABELS = ("CL Method","Optimizer","Memory","Mem. Usage (MiB) ↓","Train Time (min) ↓","AP (%) ↑","AF (pp) ↓")
GROUPS = ("EWC","DER++")
ALGOS = ("Muon","FOGO","OptCL")
COLORS = {"ink":"#151A1D","muted":"#394A53","blue":"#DFEBFF","green":"#00663E",
          "mint":"#EDF8F2","shade":"#F7F8F9","white":"#FFFFFF"}
CAPTIONS = {"within":"Shared statistical readout","raw":"Native classifier"}
WIDTHS = (101,100,259,157,145,138,138)
PAD = 12
W = sum(WIDTHS)+2*PAD
H = 327


def register():
    for root, name in (("/System/Library/Fonts/Supplemental","Times New Roman"),
                       ("/usr/share/fonts/truetype/liberation2","LiberationSerif"),
                       ("/usr/share/fonts/truetype/liberation","LiberationSerif")):
        a, b = ([".ttf"," Bold.ttf"] if name.startswith("Times") else ["-Regular.ttf","-Bold.ttf"])
        f, g = Path(root)/(name+a), Path(root)/(name+b)
        if f.exists() and g.exists():
            pdfmetrics.registerFont(TTFont("Text", str(f)))
            pdfmetrics.registerFont(TTFont("Bold", str(g)))
            return
    raise RuntimeError("Times New Roman or Liberation Serif is required")


def rank(rows, k):
    precision = 1 if k == "mib" else 2
    values = [float(f"{r[k]:.{precision}f}") for r in rows]
    order = sorted(set(values),reverse=k=="acc")
    return [order.index(v)+1 for v in values]


def display(data, head, algos=ALGOS):
    table = []
    for cl in GROUPS:
        rows = [r for r in data if r["head"]==head and r["cl"]==cl]
        assert [r["optimizer"] for r in rows] == list(algos)
        ranks = [rank(rows,k) for k in COLUMNS]
        for j,r in enumerate(rows):
            base = "Fisher" if cl=="EWC" else "Buffer + logits"
            mem = base+{"Adam":"","Muon":"","FOGO":" + centroids","OptCL":" + weights"}[r["optimizer"]]
            if head=="within":
                mem += " + stats"
            values = [cl,r["optimizer"],mem,f"{r['mib']:.1f}",f"{r['minutes']:.2f}"]
            values += [f"{r[k]:.2f} ± {r[k+'_sd']:.2f}" for k in ("acc","af")]
            table.append((values,[0,0,0]+[q[j] for q in ranks]))
    return table


def notes(head):
    if head == "within":
        return ("Stats include feature moments and the deployed linear classifier. Weights denote the saved long-term model.",
                "Memory counts extra state at task boundaries. Time includes readout construction and excludes evaluation.")
    return ("All predictions use the trained classifier. Weights denote the saved long-term model. No statistical readout is counted.",
            "Memory counts extra state at task boundaries. Time excludes statistical readout construction and evaluation.")


def pdf(out, head, table):
    n = len(table)//2
    offset = (n-len(ALGOS))*50
    height = H+offset
    c = canvas.Canvas(str(out),pagesize=(W,height),invariant=1)
    c.setTitle("Optimizers for CIFAR-100 Class-IL | "+CAPTIONS[head])
    c.setAuthor("OptCL")
    ink = HexColor(COLORS["ink"])
    def put(text,x,y,size,bold=False,color="ink",center=False,underline=False,space=W):
        font = "Bold" if bold else "Text"
        width = pdfmetrics.stringWidth(text,font,size)
        if width+4 > space:
            raise ValueError((text,width,space))
        x -= width*.5 if center else 0
        assert x >= 2 and x+width < W-2, text
        c.setFillColor(HexColor(COLORS[color]))
        c.setFont(font,size)
        c.drawString(x,height-y,text)
        if underline:
            c.setLineWidth(.65)
            c.setStrokeColor(HexColor(COLORS[color]))
            c.line(x,height-y-2.3,x+width,height-y-2.3)
        return x+width
    def rule(y,w=1.2):
        c.setStrokeColor(ink)
        c.setLineWidth(w)
        c.line(PAD+1,height-y,W-PAD-1,height-y)
    def stripe(y,h,color):
        c.setFillColor(HexColor(COLORS[color]))
        c.rect(PAD,height-y-h,W-2*PAD,h,fill=1,stroke=0)
    number = "1" if head=="within" else "2"
    pos = put("Table "+number+".", PAD+2,22,18)
    pos = put("  Optimizers with continual learning methods on CIFAR-100 Class-IL.",pos,22,18,True)
    put("  "+CAPTIONS[head]+".",pos,22,18)
    put("AP is final 100-class accuracy. AF is average forgetting over the first nine tasks. Values show mean ± SD over three class orders",PAD+2,43,16)
    pos = put("and two seeds per order. Within each method, the best value is ",PAD+2,62,16)
    pos = put("bold",pos,62,16,True)
    pos = put(" and the second best is ",pos,62,16)
    pos = put("underlined",pos,62,16,underline=True)
    put(".",pos,62,16)
    rule(73,1.45)
    stripe(78,24,"blue")
    x = PAD
    for i,(label,w) in enumerate(zip(LABELS,WIDTHS)):
        put(label,x+(6 if i<2 else w/2),95,15.7,True,center=i>=2,space=w-3)
        x += w
    rule(106,.9)
    for j,(row,ranks) in enumerate(table):
        y = 109 + j*25 + (7 if j>=n else 0)
        ours = row[1]=="OptCL"
        stripe(y,25,"mint" if ours else "shade" if j%n==0 else "white")
        x = PAD
        for i,(txt,w,r) in enumerate(zip(row,WIDTHS,ranks)):
            size = 15.2 if i==2 else 16
            put(txt,x+(6 if i<2 else w/2),y+17.4,size,r==1 or (i==1 and ours),
                "green" if ours else "ink",i>=2,r==2,w-4)
            x += w
        if j==n-1:
            rule(y+28.5,.65)
    rule(270+offset,1.45)
    for j,txt in enumerate(notes(head)):
        put(txt,PAD+3,291+offset+18*j,14,color="muted")
    c.showPage()
    c.save()


def tex(out, head, table):
    n = len(table)//2
    labels = [x.replace("%",r"\%").replace("↑",r"$\uparrow$").replace("↓",r"$\downarrow$") for x in LABELS]
    lines = [r"% Requires \usepackage[table]{xcolor}, \usepackage{booktabs,graphicx}.",
             r"\begin{table*}[t]",r"\centering",r"\begingroup",
             r"\definecolor{optrow}{HTML}{EDF8F2}\definecolor{optink}{HTML}{00663E}",
             r"\caption{\textbf{Optimizers with continual learning methods on CIFAR-100 Class-IL.} "+
             CAPTIONS[head]+r". AP is final 100-class accuracy. AF is average forgetting over the first nine tasks. "+
             r"Mean $\pm$ sample SD over three orders and two seeds per order. Within each method, best results are \textbf{bold} and second-best results are \underline{underlined}.}",
             r"\label{tab:combinations-"+("extended-" if n>3 else "")+head+"}",r"\renewcommand{\arraystretch}{1.14}",
             r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{llccccc}", r"\toprule",
             r"\rowcolor[HTML]{DFEBFF} "+" & ".join(r"\textbf{"+t+"}" for t in labels)+r" \\",r"\midrule"]
    for j,(row,ranks) in enumerate(table):
        if j==n:
            lines.append(r"\midrule")
        ours = row[1]=="OptCL"
        vals = []
        for i,(s,r) in enumerate(zip(row,ranks)):
            s = s.replace("±",r"$\pm$")
            if r==1 or (ours and i==1):
                s = r"\textbf{"+s+"}"
            if r==2:
                s = r"\underline{"+s+"}"
            if ours:
                s = r"\textcolor{optink}{"+s+"}"
            vals.append(s)
        tint = r"\rowcolor{optrow} " if ours else r"\rowcolor[HTML]{F7F8F9} " if j%n==0 else ""
        lines.append(tint+" & ".join(vals)+r" \\")
    lines.extend([r"\bottomrule",r"\end{tabular}}",r"\par\smallskip",
                  r"\begin{minipage}{\linewidth}\footnotesize "+" ".join(notes(head))+r"\end{minipage}",
                  r"\endgroup",r"\end{table*}"])
    out.write_text("\n".join(lines)+"\n")


def render(data,dest,algos=ALGOS):
    register()
    for head in HEADS:
        table = display(data,head,algos)
        name = dest/head
        pdf(name.with_suffix(".pdf"),head,table)
        tex(name.with_suffix(".tex"),head,table)
        subprocess.run(["pdftoppm","-png","-scale-to","2160","-singlefile",str(name.with_suffix(".pdf")),str(name)],check=True)
        print(name.name, len(table), "rows exported")


if __name__ == "__main__":
    with (DEST/"summary.csv").open(newline="") as f:
        records = [{k:v if k in ("cl","optimizer","head") else float(v)
                    for k,v in row.items()} for row in csv.DictReader(f)]
    assert len(records)==12 and all(row["streams"]==6 for row in records)
    render(records,DEST)
