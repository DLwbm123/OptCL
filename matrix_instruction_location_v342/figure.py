"""Show the change within the two checkpoints and their between-method contrasts."""
import csv
from decimal import Decimal, ROUND_HALF_UP
from html import escape
from pathlib import Path
import xml.etree.ElementTree as ET

root=Path(__file__).resolve().parent/'results'


def read(key):
    with (root/(key+'.csv')).open() as f:
        return list(csv.DictReader(f))


def fmt(v,signed=False):
    z=Decimal(str(v)).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)
    return ('+' if signed and z>0 else '')+str(z).replace('-','−')


def make():
    rows=read("scores")
    change={(x["comparison"],x["metric"]):float(x["delta"]) for x in read("changes")}
    assert [(r["rule"],int(r["steps"])) for r in rows]==[
        ("history",64),("reference",64),("history",421),("reference",421)]
    for r in rows:
        assert abs(100*(int(r["retained"])+int(r["lost"]))/6265-float(r['first']))<1.e-6
        assert abs(100*(int(r["retained"])+int(r["gained"]))/6265-float(r['old']))<1.e-6
    ink='#172d48'
    sub='#456076'
    green='#006961'
    bronze='#9e491f'
    light='#edf3f5'
    border='#c9d9df'
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="676" viewBox="0 0 1140 676" role="img" aria-labelledby="title desc">',
         '<title id="title">同一识别起点，两种位置训练量</title>',
         '<desc id="desc">先逐个优化器对比两个位置训练量的识别保持和位置准确率，再对比两种优化器之间的差距。</desc>',
         '<rect width="1140" height="676" fill="white"/>',
         '<g font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">']
    def label(x,y,z,color=ink,size=17,weight=400,anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(z))}</text>')
    def band(y):
        svg.append(f'<rect x="33" y="{y}" width="1074" height="38" rx="6" fill="{light}"/>')
    def rule(y):
        svg.append(f'<path d="M 36 {y} H 1104" stroke="{border}"/>')

    label(36,47,"训练完整一轮位置任务后，识别保留了多少",size=27,weight=700)
    label(36,79,"Vicuna-7B  ·  种子 44  ·  识别训练 8,192 条，位置训练从 2,048 条增至全部 13,460 条  ·  无回放",sub,16)
    band(101)
    xx=(248,366,493,616,748,881,1017)
    label(48,126,"优化器",sub,16,600)
    for x,n in zip(xx,("位置步数","识别首学","丢题","新增题","识别终测","位置终测","两项均值"),strict=True):
        label(x,126,n,sub,16,600,"middle")
    for i,(name,c) in enumerate((("固定 A",green),("FOGO",bronze))):
        y=177+100*i
        label(48,y+19,name,c,20,700)
        label(366,y+19,fmt(rows[i]["first"])+"%",c,18,600,"middle")
        for j,z in enumerate((rows[i],rows[2+i])):
            for x,s in zip(xx,(z["steps"],"",z["lost"],z["gained"],fmt(z["old"])+"%",
                               fmt(z["last"])+"%",fmt(z["ap"])+"%"),strict=True):
                label(x,y+40*j,s,c,18,650 if j else 400,"middle")
        rule(y+29+40)
    label(36,390,"两种优化器的成绩差",size=22,weight=700)
    label(1101,390,"固定 A 减 FOGO，单位为百分点",sub,16,400,"end")
    band(408)
    label(48,433,"位置训练量",sub,16,600)
    for x,t in zip((396,647,918),("识别终测差","位置终测差","两项均值差"),strict=True):
        label(x,433,t,sub,16,600,"middle")
    for j,(m,name) in enumerate([("short","64 步"),("full","421 步"),("interaction","差距的变化")]):
        y=480+45*j
        label(48,y,name,ink,17,700 if j==2 else 400)
        for x,t in zip((396,647,918),("old","last","ap"),strict=True):
            label(x,y,fmt(change[m,t],True),ink,20,700 if j==2 else 500,"middle")
    rule(590)
    label(36,620,"每种优化器从自己的同一次识别训练终点分叉。识别测 6,265 题，位置测 702 题。两项均值按任务等权。",sub,15)
    label(36,647,"差距的变化为 421 步的两臂差减去 64 步的两臂差。只有位置走完一轮，调度也随训练量改变。",sub,15)
    svg.append('</g></svg>')
    text='\n'.join(svg)+'\n'
    ET.fromstring(text)
    (root/'location.svg').write_text(text)


if __name__=='__main__':
    make()
