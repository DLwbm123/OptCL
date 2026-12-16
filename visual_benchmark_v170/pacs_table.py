"""Table for four PACS settings. Count boundary tensors, not allocator reservations."""
import csv
import html
from statistics import mean,stdev
from analyze import out,read,save,modes


def shared(method):
    # torchvision ResNet-18 stem, four 2-block stages, BN weights and biases, 7 outputs.
    w=64*3*7*7+2*64
    channels=64
    for c in (64,128,256,512):
        w+=9*channels*c+27*c*c+8*c
        if c!=channels:
            w+=c*channels+2*c
        channels=c
    w+=513*7
    assert w==11180103
    return {"plain":0,"ER":100*(3*224*224*4+8),"DER++":100*(3*224*224*4+8+7*4),"EWC":2*4*w}[method]


def build():
    groups=[]
    rows=list(csv.DictReader((out/"streams.csv").open()))
    for mode in modes:
        keep=[r for r in rows if r["bench"]=="PACS" and r["method"]==mode]
        if not keep:
            continue
        pair=[]
        for opt in ("FOGO","v169"):
            subset=[r for r in keep if r["optimizer"]==opt]
            n=len(subset)
            assert n*2==len(keep)
            common=shared(mode)/2**20
            state=[]
            for r in subset:
                run=read(out/("run-"+r["row"]+".json"))
                handoff=max(t["history"] for t in run["stages"][:-1])
                assert abs(handoff/1e6-float(r["state_mb"]))<1e-6
                state.append(handoff/2**20)
            values={}
            for k in ("minutes","ap","af"):
                xs=[float(r[k]) for r in subset]
                values[k]=mean(xs)
                values[k+"_sd"]=stdev(xs) if n>1 else ""
            mem={"plain":"","ER":"Buffer + ","EWC":"Fisher & weights + ","DER++":"Buffer & logits + "}[mode]
            mem+=("codebook state" if opt=="FOGO" else "low-rank state")
            pair.append(dict(method=mode,optimizer=opt,n=n,memory=mem,shared_mib=common,optimizer_mib=mean(state),
                             total_mib=common+mean(state),**values))
        groups.append(pair)
    if not groups:
        return
    save("pacs-table",[r for pair in groups for r in pair])
    draw(groups)


def draw(groups):
    ink="#14293c"
    green="#086144"
    blue="#4a6174"
    bottom=163+len(groups)*117
    height=bottom+124
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="ttl des" viewBox="0 0 1590 {height}">',
         '<title id="ttl">Continual learning on PACS Domain-IL</title>',
         '<desc id="des">Matched four-domain task streams. Memory sums the shared method and optimizer handoff.</desc>',
         f'<rect width="1590" height="{height}" fill="white"/>',
         '<g font-family="Arial,Helvetica,sans-serif">']
    def text(x,y,s,size=20,color=ink,bold=False,left=False):
        anchor="start" if left else "middle"
        w=700 if bold else 400
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{w}" text-anchor="{anchor}">{html.escape(str(s))}</text>')
    def line(y,w=1):
        svg.append(f'<path d="M32 {y}H1558" stroke="{ink}" stroke-width="{w}"/>')
    text(41,47,"PACS Domain-IL   /   Continual learning methods and matrix optimizers",30,ink,True,True)
    complete=len(groups)==4 and all(pair[0]["n"]==6 for pair in groups)
    subtitle="Three domain orders × two seeds per setting" if complete else "Interim results from complete pairs only"
    text(41,83,subtitle+"    ·    ImageNet-pretrained ResNet-18    ·    Mean ± sample SD when available",19,blue,False,True)
    svg.append('<rect x="32" y="109" width="1526" height="54" fill="#e1ecff"/>')
    xs=(45,188,355,750,894,1074,1256,1459)
    for j,h in enumerate(["CL method","Optimizer","Memory","Pairs","State (MiB) ↓","Time (min)","AP (%) ↑","AF (pt) ↓"]):
        text(xs[j],143,h,20,ink,True,j<3)
    line(109,2)
    line(163)
    for k,pair in enumerate(groups):
        top=163+117*k
        svg.append(f'<rect x="32" y="{top+56}" width="1526" height="54" fill="#edf8f2"/>')
        for i,v in enumerate(pair):
            y=top+36+i*55
            color=green if i else ink
            text(xs[0],y,"None" if v["method"]=="plain" else v["method"],20,ink,True,True)
            text(xs[1],y,v["optimizer"],21,color,True,True)
            text(xs[2],y,v["memory"],19,ink,False,True)
            text(xs[3],y,v["n"],19,blue)
            for j,key in enumerate(["total_mib","minutes","ap","af"]):
                a=v[key]
                b=pair[1-i][key]
                win=(a>b if key=="ap" else a<b) and key!="minutes" and abs(a-b)>1e-6
                label=f"{a:.2f}"
                if key in ("ap","af") and v["n"]>1:
                    label+=f' ± {v[key+"_sd"]:.2f}'
                text(xs[4+j],y,label,20,color,win)
        line(top+117,2 if top+117==bottom else 1)
    text(41,bottom+36,"State includes the shared CL tensors and the largest optimizer handoff to a subsequent task. It excludes the model and temporary buffers.",18,blue,False,True)
    text(41,bottom+70,"Time includes training-loop evaluation and varies with GPU sharing. AP is the final mean over four domains. AF uses the first three domains.",18,blue,False,True)
    text(41,bottom+103,"Bold marks the better mean within a pair of rows. The table reports local reruns and uses a different memory definition from the paper.",18,blue,False,True)
    svg.append("</g></svg>")
    (out/"pacs-table.svg").write_text("\n".join(svg)+"\n")


if __name__=="__main__":
    build()
