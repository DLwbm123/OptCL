"""Final task profiles and additive components of each within-stream difference."""
import json
from pathlib import Path
from statistics import mean
from analyze import out,load,scores,table
from plot import Drawing,ink,muted,blue,green,orange,grid


def make(n):
    cfg=json.loads(Path(f"phase{n}.json").read_text())
    assert cfg["confirmation"]
    main=cfg["primary"]
    control,=set(map(int,cfg["arms"]))-{0,99,main}
    data=load(n)
    order=[main,0,99,control]
    profiles=[]
    diff=[]
    for m,kind in [(1,"transformer"),(0,"cnn")]:
        for a in order:
            runs=[data[m,p,a]["stages"] for p in range(4)]
            for j in range(10):
                profiles.append(dict(model=kind,arm=a,task=j+1,
                    start=mean(r[j]["seen"][j]/5 for r in runs),
                    seen=mean(r[-1]["seen"][j]/5 for r in runs),
                    within=mean(r[-1]["within"][j]/5 for r in runs),
                    to_last=mean(r[-1]["groups"][j][-1]/5 for r in runs)))
        for b in order[1:]:
            for i,(c,s) in enumerate(cfg["pairs"]):
                left=data[m,i,main]["stages"]
                right=data[m,i,b]["stages"]
                x,y=scores(left),scores(right)
                d={k:x[k]-y[k] for k in x}
                late=mean((left[-1]["seen"][j]-right[-1]["seen"][j])/5 for j in range(5,9))
                early=.5*d["early"]
                recent=.4*late
                last=.1*d["last"]
                peaks=d["entry"]+d["peak_bias"]
                assert abs(early+recent+last-d["acc"])<1e-8
                assert abs(peaks-d["old"]-d["af"])<1e-8
                assert abs(d["within"]-d["competition"]-d["old"])<1e-8
                diff.append(dict(model=kind,arm=main,ref=b,order=c,seed=s,delta=d["acc"],
                            part_1_5=early,part_6_9=recent,part_10=last,delta_old=d["old"],
                            delta_within=d["within"],less_competition=-d["competition"],
                            delta_peak=peaks,delta_forgetting=d["af"]))
    table(out/f"components-{n}.csv",diff)
    table(out/f"profiles-{n}.csv",profiles)
    figure(n,profiles,main,control)


def figure(n,rows,main,control):
    chart=Drawing(1140,764,"十任务结束后，最早学到的类别还剩多少？",
        "CIFAR-100 开发留出集。横轴为任务到达顺序，每点是同一组十类在四个类序与种子组合中的均值。")
    styles=[(99,"FOGO",orange,"4 5"),(0,"v167i",blue,"11 5"),
            (control,f"归因对照（{control}）",muted,"2 3"),(main,f"候选（{main}）",green,"")]
    for j,(_,label,col,dash) in enumerate(styles):
        loc=88+j*260
        chart.line(loc,108,loc+54,108,col,3.5,dash)
        chart.text(loc+66,114,label,17,col,"start",600)
    for i,(model,label) in enumerate([("transformer","DeiT-Tiny"),("cnn","ResNet-18")]):
        for j,(score,title) in enumerate([("seen","百类联合准确率"),("within","原任务十类组内准确率")]):
            x0=82+550*i
            top=174+288*j
            x=lambda t:x0+49*(t-1)
            y=lambda u:top+192-1.92*u
            chart.text(x(5.5),top-17,label+"  ·  "+title,18,ink,"middle",600)
            for v in [0,25,50,75,100]:
                chart.line(x(1),y(v),x(10),y(v),grid,1.3)
                chart.text(x0-14,y(v)+5,f"{v}%",14,muted,"end")
            chart.line(x(5.5),y(100),x(5.5),y(0),muted,1,"4 4")
            for t in range(1,11):
                chart.text(x(t),y(0)+24,f"T{t}",14,muted,"middle")
            for a,_,col,dash in styles:
                pts=[z for z in rows if z["model"]==model and z["arm"]==a]
                assert [r["task"] for r in pts]==list(range(1,11))
                for k1,k2 in zip(pts[:-1],pts[1:]):
                    chart.line(x(k1["task"]),y(k1[score]),x(k2["task"]),y(k2[score]),
                               col,3.3 if main==a else 2.3,dash)
                for pt in pts:
                    chart.dot(x(pt["task"]),y(pt[score]),4.1 if main==a else 2.6,col)
    chart.line(32,703,1108,703,grid,1.3)
    chart.text(32,736,"虚线左侧是最早五组。上排为实际联合预测，下排仅用于诊断，评价时限制在正确任务内。",16,muted)
    chart.write(f"retention-{n}.svg")


if __name__=="__main__":
    for file in sorted(Path(".").glob("phase[0-9]*.json")):
        config=json.loads(file.read_text())
        if config.get("confirmation"):
            make(config["id"])
