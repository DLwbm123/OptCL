"""Recognition accounting and repeated terminal accuracy. Read only the published counts."""
import csv
from decimal import Decimal,ROUND_HALF_UP
from html import escape
from pathlib import Path
import xml.etree.ElementTree as ET

root=Path(__file__).resolve().parent/'results'


def load(name):
    with (root/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def fmt(x,signed=False):
    value=Decimal(str(x)).quantize(Decimal(".01"),rounding=ROUND_HALF_UP)
    return ('+' if signed and value>0 else '')+str(value).replace('-','−')


def draw():
    ink,teal,fire,sub,border,pale='#162f49','#006962','#a1441d','#466179','#d5dfe5','#f0f5f7'
    scores=[v for v in load('scores') if v['scope']=='complete']
    seeds=load("seeds")
    assert [v['rule'] for v in scores]==['history','reference']
    data=['<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="600" viewBox="0 0 1140 600" role="img" aria-labelledby="head desc">',
          '<title id="head">识别首学和切换后的变化，及两次完整终测</title>',
          '<desc id="desc">上表从识别首学正确数减去丢题，再加新增题。下表给出两个种子固定 A 和 FOGO 的识别与位置终测和均值。</desc>',
          '<rect width="1140" height="600" fill="white"/>',
          '<g font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">']
    def label(x,y,text,c=ink,size=17,w=400,anchor="start"):
        data.append(f'<text x="{x}" y="{y}" font-weight="{w}" text-anchor="{anchor}" fill="{c}" font-size="{size}">{escape(str(text))}</text>')
    def line(x,y,u,v):
        data.append(f'<path d="M {x} {y} L {u} {v}" stroke="{border}" stroke-width="1"/>')
    def rect(x,y,w,h,c):
        data.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="{c}"/>')
    label(36,46,'学完位置后，还有多少识别题能答对',size=27,w=700)
    label(36,77,'种子 43   ·   先训练 8,192 条识别对话，再训练 2,048 条位置对话   ·   两次都测完整 6,265 道识别题',sub,16)
    rect(34,100,1072,39,pale)
    cols=[228,413,590,778,1006]
    for x,name in zip(cols,['识别刚学完','由对转错','由错转对','识别终测','终测正确率']):
        label(x,125,name,sub,16,500,'middle')
    for y,c,key,z in zip([182,236],[teal,fire],['固定 A','FOGO'],scores):
        label(49,y,key,c,19,700)
        i,l,n=[int(z[k]) for k in ['kept','lost','gained']]
        assert abs(100*(i+n)/6265-float(z['old']))<1.e-6
        for x,k in zip(cols,[f'{i+l:,}',f'{l:,}',f'{n:,}',f'{i+n:,}',fmt(z['old'])+'%']):
            label(x,y,k,c,23,650,"middle")
        for x,s in zip([321,502,687],['−','+','=']):
            label(x,y,s,sub,21,500,"middle")
    line(35,259,1105,259)
    label(36,304,'两颗训练种子的终测正确率',size=22,w=700)
    for x,c,name in [(458,teal,'固定 A'),(568,fire,'FOGO')]:
        rect(x,290,14,14,c)
        label(x+23,303,name,c,16,650)
    label(1101,303,'差值为固定 A 减 FOGO，单位为百分点',sub,15,400,'end')
    for j,(m,caption) in enumerate([('old','识别 · 6,265 题'),('last','位置 · 702 题'),('ap','两任务均值')]):
        x=40+j*365
        rect(x,327,332,35,pale)
        label(x+14,350,caption,sub,16,600)
        for k,z in enumerate([v for v in seeds if v['metric']==m]):
            y=396+k*48
            label(x+10,y,"均值" if z['seed']=='mean' else '种子 '+z['seed'],sub,15)
            if k==2:line(x+10,y-31,x+318,y-31)
            for t,text,c in [(167,fmt(z['history'])+'%',teal),(247,fmt(z['reference'])+'%',fire),
                             (319,fmt(z['delta'],True),ink)]:
                label(x+t,y,text,c,17,700 if k==2 else 500,'end')
    line(35,518,1105,518)
    label(36,549,'种子 42 只在 256 道识别题上测过首学，完整题库的首学与净变化仅报告种子 43。',sub,15)
    label(36,575,'两个任务的均值按任务等权。两颗种子使用相同测试题，不等于两份独立测试集。',sub,15)
    data.append('</g></svg>')
    text='\n'.join(data)+'\n'
    ET.fromstring(text)
    (root/"retention.svg").write_text(text)


if __name__=='__main__':
    draw()
