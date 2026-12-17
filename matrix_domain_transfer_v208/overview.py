"""One row per setting, only within-setting comparisons to the matching baseline."""
from pathlib import Path
from decimal import Decimal,ROUND_HALF_UP
from html import escape
import csv

here=Path(__file__).resolve().parent


def summary():
    rows=[]
    for dataset,model,source in (
        ("CIFAR-100 / class","ResNet-18","matrix_standalone_v204"),
        ("CIFAR-100 / class","DeiT-Tiny","matrix_standalone_v204"),
        ("CIFAR-100 / task ID","AlexNet","matrix_task_transfer_v206"),
        ("PACS / domain","ResNet-18","matrix_domain_transfer_v208"),
        ("PACS / domain","DeiT-Tiny","matrix_domain_transfer_v208"),
        ("CIFAR-100 / DER++","ResNet-18","matrix_gradient_profile_v203")):
        key="drift-summary.csv" if "DER++" in dataset else "summary.csv"
        with (here.parent/source/"results"/key).open() as f:
            part={r["role"]:r for r in csv.DictReader(f)
                  if r.get("model") in (None,"cnn" if model=="ResNet-18" else "transformer")}
        a,b,d=(part[k] for k in ("drift","FOGO","delta"))
        for k in ("old","learn","af","ap","last"):
            assert abs(float(a[k])-float(b[k])-float(d[k]))<1.e-5
        rows.append(dict(setting=dataset,model=model,n=a["n"],replay="DER++" in dataset,
                         ap=a["ap"],fogo=b["ap"],ap_delta=d["ap"],af_delta=d["af"],
                         old_delta=d["old"],learn_delta=d["learn"],last_delta=d["last"],source=source))
    return rows


def fmt(v,signed=True):
    x=Decimal(v).quantize(Decimal("0.01"),rounding=ROUND_HALF_UP)
    return (f"{x:+.2f}" if signed else f"{x:.2f}").replace("-","−")


def plot(rows):
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1220" height="582" viewBox="0 0 1220 582" role="img" aria-labelledby="title">',
         '<title id="title">Development results of v203 drift and its matched FOGO baselines</title>',
         '<rect width="1220" height="582" fill="#fafbfc"/>',
         '<g font-family="Arial,Helvetica,sans-serif">']
    def label(x,y,s,sz=18,wt=400,anchor="start",color="#22344d"):
        out.append(f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{wt}" text-anchor="{anchor}" fill="{color}">{escape(str(s))}</text>')
    label(28,42,"Transfer of one update rule across visual tasks",26,700)
    label(28,73,"v203 drift on development data     /     AP in percent     /     Differences in points relative to FOGO",17)
    out.append('<rect x="22" y="94" width="1176" height="41" fill="#203550"/>')
    for x,title in ((36,"Training protocol"),(277,"Network"),(441,"Pairs"),(532,"AP"),(628,"FOGO"),(730,"Δ AP ↑"),(844,"Δ AF ↓"),(950,"Δ Old ↑"),(1056,"Δ Learn ↑"),(1156,"Δ Last ↑")):
        label(x,121,title,16,600,"start" if x<400 else "middle","#fff")
    label(36,164,"NO REPLAY",14,700,color="#43637b")
    for i,r in enumerate(rows):
        y=198+46*i+(43 if i==5 else 0)
        if i==5:
            label(36,y-34,"EXTERNAL REPLAY",14,700,color="#43637b")
        out.append(f'<rect x="22" y="{y-28}" width="1176" height="42" fill="{("#edf2f6" if i%2==0 else "#fff")}"/>')
        label(36,y,r["setting"])
        label(277,y,r["model"])
        label(441,y,r["n"],17,400,"middle")
        for x,k in ((532,"ap"),(628,"fogo")):
            label(x,y,fmt(r[k],False),18,600 if k=="ap" else 400,"middle")
        for x,k in ((730,"ap_delta"),(844,"af_delta"),(950,"old_delta"),(1056,"learn_delta"),(1156,"last_delta")):
            sign=float(r[k])*(-1 if k=="af_delta" else 1)
            label(x,y,fmt(r[k]),17,600,"middle","#077363" if sign>0 else "#97371f" if sign<0 else "#3c5364")
    label(28,527,"Old = final accuracy on earlier tasks.    Learn = accuracy immediately after each task.    Last = final task.",16)
    label(28,554,"Class and domain inference use no task ID. The task-ID row uses a mask. The DER++ trainer manages the buffer.",16)
    out.append("</g></svg>")
    return "\n".join(out)+"\n"


if __name__=="__main__":
    rows=summary()
    with (here/"results"/"overview.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,list(rows[0].keys()),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (here/"results"/"overview.svg").write_text(plot(rows))
