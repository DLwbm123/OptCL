"""Show early stopping, validation-selected prefixes and the two local controls."""
from pathlib import Path
import csv
from statistics import mean

here = Path(__file__).resolve().parent
out = here/"results"


def table(name):
    with name.open() as f:
        return list(csv.DictReader(f))


def draw():
    rows=table(out/"streams.csv")
    folder=here.parent/"matrix_direction_control_v189"/"results"
    complete=here.parent/"matrix_signed_response_v185"/"results"
    def values(file,role):
        r=next(x for x in table(file) if x["role"]==role)
        if role in ("length","linear"):
            cells=table(folder/(role+"-cells.csv"))
            sel=sum(int(q["selected"])*67 for q in cells if q["role"]==role and q["task"]==q["stage"])/2
        else:
            sel=mean(int(q["selected"]) for q in rows if q["role"]==role)
        assert sel<=float(r["steps"])
        return [float(r[k]) for k in ("steps","ap","af","old","learn","last")]+[sel]
    bars=[
        ("FOGO",values(out/"spent-summary.csv","FOGO")),
        ("任务内位移",values(complete/"reset-summary.csv","reset")),
        ("每任务限额",values(out/"spent-summary.csv","spent")),
        ("极短训练",values(out/"kept-summary.csv","kept")),
        ("仅匹配步幅",values(folder/"length-summary.csv","length")),
        ("单位谱度量",values(folder/"linear-summary.csv","linear"))]
    dark="#162e46"
    blue="#295e8f"
    slate="#4d6478"
    gray="#cfdae5"
    green="#006c54"
    text=['<svg xmlns="http://www.w3.org/2000/svg" width="1360" height="762" viewBox="0 0 1360 762" role="img">',
      '<title>百类任务增量的预算和方向检验</title>',
      '<desc>限制每任务尝试的更新数后 AP 比 FOGO 高 3.44 点。更短的训练降低了新类性能。</desc>',
      '<rect width="1360" height="762" fill="white"/>',
      '<g font-family="Arial, PingFang SC, Noto Sans CJK SC, Microsoft YaHei, sans-serif">']
    def rect(x,y,w,h,color):
        text.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')
    def s(x,y,value,size=21,ink=dark,weight=400,anchor="start"):
        text.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{ink}" font-weight="{weight}" text-anchor="{anchor}">{value}</text>')
    def number(v):
        return f"{v:,.1f}".replace(".0","")
    s(44,56,"每任务更新数不超过 FOGO，最终 AP 仍高 3.44 点",34,dark,700)
    s(45,96,"CIFAR-100    /    给任务编号    /    AlexNet 无回放    /    十个任务，两颗种子    /    训练集留出",20,slate)
    rect(44,127,1272,2,dark)
    rect(44,129,1272,50,"#ecf3f9")
    s(58,161,"训练条件",20,dark,700)
    s(270,161,"实际更新数与选中前缀",20,dark,700)
    s(635,161,"实际步数",20,dark,700,"middle")
    xs=[775,893,1013,1133,1254]
    for x,title in zip(xs,("AP ↑","AF ↓","旧组 ↑","首学 ↑","末组 ↑")):
        s(x,161,title,20,dark,700,"middle")
    for i,(title,z) in enumerate(bars):
        y=216+59*i+(55 if i>=4 else 0)
        color=green if i==2 else dark
        bold=700 if i==2 else 400
        if i==2:
            rect(44,y-34,1272,57,"#e8f6f0")
        if i==4:
            rect(44,420,1272,1,gray)
            s(58,453,"两个机制对照均沿用原早停规则",19,slate,600)
        s(58,y+6,title,22,color,bold)
        rect(268,y-10,round(z[0]/54000*270,2),19,gray)
        rect(268,y-10,round(z[-1]/54000*270,2),19,green if i==2 else blue)
        s(635,y+6,number(z[0]),21,color,bold,"middle")
        for x,v in zip(xs,z[1:6]):
            s(x,y+6,f"{v:.2f}",22,color,bold,"middle")
    rect(44,596,1272,2,dark)
    rect(52,625,28,15,blue)
    s(94,640,"实际训练中截至最佳验证轮次的前缀",18,slate)
    rect(504,625,28,15,gray)
    s(546,640,"最佳轮次之后继续尝试的更新",18,slate)
    s(1304,640,"每一行均按两个种子取均值",18,slate,400,"end")
    s(49,687,"限额逐任务采用 FOGO 实际训练轮数。极短训练只允许用到 FOGO 最佳验证轮次，FOGO 自己仍跑到正常早停。",19,slate)
    s(49,723,"AP、旧组、首学和末组为正确率（%），AF 为百分点。控制更新次数没有控制每步用时或计算量。",19,slate)
    text.append("</g></svg>")
    (out/"budget.svg").write_text("\n".join(text)+"\n")


if __name__=="__main__":
    draw()
