"""Plot percentages from unrounded counts using only the Python standard library."""
from pathlib import Path
from html import escape
from decimal import Decimal,ROUND_HALF_UP
import csv

out=Path(__file__).resolve().parent/'results'
scores={(r['init'],r['rule']):r
        for r in csv.DictReader((out/'scores.csv').open())}
ink,teal,orange,grey,line='#152c42','#006d71','#ad4d1d','#53677a','#d9e3e8'
parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="464" viewBox="0 0 1120 464" role="img" aria-labelledby="t d">',
       '<title id="t">识别首学和切换后的得分</title>',
       '<desc id="d">预训练投影提高了两者首学。进入位置任务后，A 识别正确数减少 6 题，FOGO 增加 14 题。</desc>',
       '<rect width="1120" height="464" fill="#fff"/>',
       '<g font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">']
def text(x,y,s,size=16,c=ink,anchor="start",weight=400):
    parts.append(f'<text x="{x}" y="{y}" fill="{c}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}">{escape(str(s))}</text>')
def path(x,y,u,v,c=line,w=1):
    parts.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{c}" stroke-width="{w}" stroke-linecap="round"/>')
def point(x,y,c,square=False):
    if square:
        parts.append(f'<rect x="{x-6}" y="{y-6}" width="12" height="12" fill="{c}" stroke="white" stroke-width="1.6"/>')
    else:
        parts.append(f'<circle cx="{x}" cy="{y}" r="7.4" fill="{c}" stroke="white" stroke-width="1.6"/>')
def fmt(v):
    return str(Decimal(v).quantize(Decimal(".01"),rounding=ROUND_HALF_UP))+'%'
text(35,39,'视觉投影改变首学起点，训练位置后识别分差缩小',25,weight=700)
for x,c,lab,b in [(870,teal,'固定 A',False),(985,orange,'FOGO',True)]:
    point(x,32,c,b)
    text(x+15,38,lab,17,c,weight=600)
text(35,70,"CL4VQA  ·  7B  ·  每任务 64 步  ·  同一批 256 道识别题  ·  seed 42",16,grey)
path(556,100,556,397)
for left,label,pts,caps in [(90,"01    只换投影初值，比较识别首学",
        [('random','learned'),('pretrained','learned')],["随机投影","预训练投影"]),
        (643,"02    预训练投影下，追踪同一批识别题",
        [('pretrained','learned'),('pretrained','old')],["刚学完识别","再学完位置"])]:
    text(left-50,115,label,19,weight=700)
    xs=[left+88,left+331]
    for tick in [0,10,20,30,40,50]:
        y=370-tick*4.27
        path(left,y,left+411,y)
        text(left-12,y+5,str(tick)+'%',14,grey,"end")
    for x,cap in zip(xs,caps):
        text(x,398,cap,16,grey,"middle")
    for rule,c,square in [('history',teal,False),('reference',orange,True)]:
        vs=[scores[k,rule][metric] for k,metric in pts]
        ys=[370-float(v)*4.27 for v in vs]
        path(xs[0],ys[0],xs[1],ys[1],c,3.5)
        for j,(x,y,v) in enumerate(zip(xs,ys,vs)):
            point(x,y,c,square)
            text(x+(13 if j else -13),y+6,fmt(v),16,c,"start" if j else "end",650)
path(35,419,1084,419)
text(35,446,"两次评测之间，A 丢 18 题、新答对 12 题。FOGO 丢 12 题、新答对 26 题。两者初次都答对的 67 题中，分别保住 65 和 63 题。",15,grey)
parts.append('</g></svg>')
(out/'recognition.svg').write_text('\n'.join(parts)+'\n')
