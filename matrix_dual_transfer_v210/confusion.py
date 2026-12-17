"""Post-hoc decomposition of classification accuracy and final group choices."""
from statistics import mean
from analyze import out,prior,read,save,here


def records():
    assert (out/"decision.json").exists()
    plan=read(here/"plan.json")
    rows=[]
    for i,job in enumerate(plan["jobs"]):
        phase,m,j,o,seed=job
        if phase!=5 or plan["rules"][i]!="full":
            continue
        source=lambda a:read(prior/f"run-5-{m}-{j}-{a}.json")
        for role,r in (("FOGO",source(99)),("v168",source(1)),("v209",read(out/f"run-{i}.json"))):
            for t,s in enumerate(r["stages"],1):
                for k,(h,w,c) in enumerate(zip(s["hits"],s["within"],s["groups"],strict=True),1):
                    assert 0<=h<=w<=500 and len(c)==t and h<=c[k-1] and sum(c)==500
                    rows.append(dict(model=r["model"],role=role,order=o,seed=seed,stage=t,task=k,
                                     within=w/5,correct=h/5,gap=(w-h)/5,
                                     **{f"to{l+1}":(c[l]/5 if l<len(c) else None) for l in range(10)}))
    assert len(rows)==1320
    save(out,"competition",rows)
    return rows


def figure(rows):
    summary=[]
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1190" height="956" viewBox="0 0 1190 956" role="img" aria-labelledby="title desc">',
         '<title id="title">Where the images are classified after task ten</title>',
         '<desc id="desc">Each heatmap cell gives the share of an actual task predicted in one of the ten groups, as a percent. Teal shows matching groups. Orange shows cross-group errors.</desc>',
         '<rect width="1190" height="956" fill="#fbfcfd"/>',
         '<g font-family="Arial,Helvetica,sans-serif">']
    add=svg.append

    def text(x,y,s,sz=15,weight=400,anchor="middle",color="#173347"):
        add(f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{s}</text>')

    text(31,38,"Which group wins after ten tasks?",26,700,"start")
    text(31,68,"CIFAR-100   /   Rows are true groups. Columns are predicted groups. Each cell is a percent of the row.",17,400,"start")
    for i,(name,kind) in enumerate((("ResNet-18","cnn"),("DeiT-Tiny","transformer"))):
        for j,method in enumerate(["FOGO","v168","v209"]):
            f=[v for v in rows if v["model"]==kind and v["role"]==method and v["stage"]==10]
            assert len(f)==40
            old=[z for z in f if z["task"]<10]
            last=[z for z in f if z["task"]==10]
            summary.append(dict(model=kind,role=method,old=mean(z["correct"] for z in old),
                                old_within=mean(z["within"] for z in old),last=mean(z["correct"] for z in last),
                                last_within=mean(z["within"] for z in last),
                                last_to_first=mean(z["to1"] for z in last),
                                old_to_last=mean(z["to10"] for z in old),
                                **{f"pred{k}":mean(z[f"to{k}"] for z in f) for k in range(1,11)}))
            x=111+j*365
            y=150+i*372
            if i==0:
                text(x+149,105,method,21,700)
            if j==0:
                add(f'<g transform="translate(37,{y+150}) rotate(-90)">')
                text(0,0,name,21,700)
                add("</g>")
            for t in range(1,11):
                text(x+30*t-15,y-9,t,14)
                text(x-17,y+30*t-10,t,14)
                part=[r for r in f if r["task"]==t]
                assert len(part)==4
                for k in range(1,11):
                    v=mean(z[f"to{k}"] for z in part)
                    col="#006a67" if k==t else "#b64114"
                    a=(v/100)**.60
                    u=x+(k-1)*30
                    b=y+(t-1)*30
                    add(f'<rect x="{u}" y="{b}" width="29" height="29" fill="{col}" fill-opacity="{a:.4f}"/>')
                    if v>=.5:
                        text(u+14.5,b+19,int(v+.5),13,500,color="#fff" if a>=.64 else "#173347")
            text(x+150,y+323,f'Last group receives {summary[-1]["pred10"]:.1f}% of predictions',15,500)
    text(33,886,"Teal = predicted group matches the true group. Orange = a different group wins. Blank cells are below 0.5%.",16,400,"start")
    text(33,914,"Two orders × two seeds. Groups have equal size. A group match does not guarantee the correct class.",16,400,"start")
    add("</g></svg>")
    (out/"groups.svg").write_text("\n".join(svg)+"\n")
    save(out,"groups",summary)


if __name__=="__main__":
    figure(records())
