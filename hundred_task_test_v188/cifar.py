"""Draw the paired test sets without pooling their protocols or AF definitions."""
import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from html import escape
from statistics import mean

here = Path(__file__).resolve().parent
out = here/"results"


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def draw():
    dark, light, rule = "#172d42", "#51667b", "#dce4eb"
    green, rust, blue = "#006852", "#a4462a", "#275a99"
    pieces = ['<svg xmlns="http://www.w3.org/2000/svg" width="1360" height="822" viewBox="0 0 1360 822" role="img">',
              '<title>两个 CIFAR 正式协议下的 AP、遗忘、首学与终点保持</title>',
              '<desc>十类共享头的 AP 提高 3.09 点，百类给任务编号提高 2.78 点。两项配置不同，首学均下降。</desc>',
              '<rect width="1360" height="822" fill="white"/>',
              '<g font-family="Arial, PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif">']

    def txt(x, y, s, size=20, color=dark, weight=400, anchor="start"):
        pieces.append(f'<text x="{x}" y="{y}" fill="{color}" font-weight="{weight}" font-size="{size}" text-anchor="{anchor}">{escape(s)}</text>')

    def rect(x,y,w,h,c):
        pieces.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    def line(x1,y1,x2,y2,w=1,c=rule):
        pieces.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke-width="{w}" stroke="{c}"/>')

    def delta(x):
        return f"{x:+.2f}".replace("-","−")

    def label(v):
        return str(Decimal(v).quantize(Decimal(".01"),rounding=ROUND_HALF_UP))

    txt(46,57,"两个 CIFAR 设置下，旧组保持的收益超过了首学损失",33,dark,700)
    txt(46,96,"同机 FOGO 配对结果    /    完整任务序列    /    官方测试集    /    两项分别使用开发时选定的配置",20,light)
    line(46,126,1314,126,2,dark)
    rect(46,128,1268,48,"#edf3fa")
    for x,s in [(61,"数据集与协议"),(352,"优化器"),(639,"AP (%) ↑"),(840,"AF (点) ↓"),
                (1006,"旧组 (%)"),(1124,"首学 (%)"),(1246,"末组 (%)")]:
        txt(x,159,s,20,dark,700,"start" if x<500 else "middle")
    data = table(out/"both-phases.csv")
    summaries = []
    for j,(base,task,caption,arm,name) in enumerate([
        (here.parent/"cifar_transfer_v180"/"results","CIFAR-10","共享头 · DER++ · 5 对","rms","统一步幅"),
        (out,"CIFAR-100","任务编号 · 无回放 · 4 对","reset","任务内位移")]):
        summary = {v["role"]:v for v in table(base/"summary.csv")}
        summaries.append((task,summary["delta"]))
        a,b = summary["FOGO"],summary[arm]
        y = 209+110*j
        txt(61,y+3,task,23,dark,700)
        txt(61,y+39,caption,18,light)
        rect(334,y+16,980,49,"#eaf6f2")
        for k,(title,row,other) in enumerate([("FOGO",a,b),(name,b,a)]):
            yy = y+49*k
            txt(352,yy,title,22,green if k else dark,700 if k else 400)
            for x,key in [(639,"ap"),(840,"af"),(1006,"old"),(1124,"learn"),(1246,"last")]:
                better = (float(row[key])-float(other[key])) * (-1 if key=="af" else 1)>0
                s = label(row[key])
                if key in ("ap","af"):
                    s += " ± "+label(row[key+"_sd"])
                txt(x,yy,s,22,green if (k and better) else dark,700 if better else 400,"middle")
        line(46,y+71,1314,y+71,1 if not j else 2,rule if not j else dark)
    txt(46,425,"AP 和 AF 为均值 ± 样本标准差。粗体为组内更优值。AF 沿用各自协议，首学按每组刚训练完时的准确率计算。",18,light)

    txt(46,492,"相对 FOGO 的 AP 变化来自哪里",26,dark,700)
    txt(1313,491,"单位为百分点",18,light,400,"end")
    for j,(task,z) in enumerate(summaries):
        left = 48 + j*661
        zero = left+317
        if j:
            line(left-29,519,left-29,760)
        txt(left,554,task,23,blue,700)
        txt(left+600,554,"AP  "+delta(float(z["ap"])),24,green,700,"end")
        rows = [r for r in data if r["benchmark"]==z["benchmark"]]
        values = []
        for k,(key,title) in enumerate([("learn","首学"),("next_contribution","第一次切换"),("later_contribution","后续切换")]):
            d = mean(float(r[key]) for r in rows if r["role"]!="FOGO")-mean(float(r[key]) for r in rows if r["role"]=="FOGO")
            values.append(d)
            color = green if d>0 else rust
            y = 608+54*k
            txt(left,y+7,title,20)
            w = round(39*abs(d),2)
            rect(zero-w if d<0 else zero,y-11,w,22,color)
            txt(zero+(-w-10 if d<0 else w+10),y+7,delta(d),20,color,700,"end" if d<0 else "start")
        line(zero,577,zero,745,1.5,"#879aaa")
        assert abs(sum(values)-float(z["ap"])) < 1e-5
    line(46,765,1314,765)
    txt(46,797,"切换贡献按全部任务数折算。十类使用固定类序，百类种子同时决定类序。百类采用相同验证早停规则，本方法多更新 39.2%。",18,light)
    pieces.append("</g></svg>")
    (out/"cifar.svg").write_text("\n".join(pieces)+"\n")


if __name__ == "__main__":
    draw()
