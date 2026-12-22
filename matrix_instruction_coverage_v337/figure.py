"""Draw task scores and matched differences from the published aggregates."""
import csv
from decimal import Decimal,ROUND_HALF_UP
from html import escape
from pathlib import Path
import math
import xml.etree.ElementTree as ElementTree

out=Path(__file__).resolve().parent/'results'
def table(name):
    with (out/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))
def fmt(v,signed=False):
    x=Decimal(str(v)).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)
    return (('+' if x>0 else '') if signed else '')+str(x).replace('-','−')


def assemble():
    full=[t for t in table('scores') if t['scope']=='complete']
    whole=next(t for t in table('macro') if t['scope']=='complete')
    assert [z['task'] for z in full]==['recognition','location']
    right=[]
    for label,t in zip(["识别  ·  6,265 题","位置  ·  702 题","两任务等权均值"],full+[whole],strict=True):
        right.append((label,t['history'],t['reference'],t["left_minus_right_pp"],t['conditional_image_se']))
    groups=table('short_and_long')
    contrasts=table('gap_change')
    left=[]
    for steps in ['64','256']:
        for key,item in [('learned','识别首学'),('old','位置后识别')]:
            contrast=next(x for x in contrasts if x["left"]=='history_'+steps and x['metric']==key)
            a,b=[x[key] for x in groups if x['steps']==steps]
            left.append((steps+' 步  ·  '+item,a,b,contrast["paired_change"],contrast["conditional_image_se"]))
    return left,right


def draw(left,right):
    navy,teal,ochre,grey,line='#142d45','#00696b','#a2491c','#465f75','#d5e0e6'
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="562" viewBox="0 0 1180 562" role="img" aria-labelledby="title desc">',
         '<title id="title">增加识别训练量后的配对比较</title>',
         '<desc id="desc">原有 256 题比较两种识别训练预算，两项完整题库只比较长程训练后的终点。</desc>',
         '<rect width="1180" height="562" fill="#fff"/>',
         '<g font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">']
    def text(x,y,s,sz=16,c=navy,anchor="start",w=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{w}" text-anchor="{anchor}" fill="{c}">{escape(str(s))}</text>')
    def path(x1,y1,x2,y2,c=line,w=1):
        svg.append(f'<line x1="{x1}" x2="{x2}" y1="{y1}" y2="{y2}" stroke="{c}" stroke-linecap="round" stroke-width="{w}"/>')
    def dot(x,y,c):
        if c==ochre:
            svg.append(f'<rect x="{x-5.8}" y="{y-5.8}" width="11.6" height="11.6" fill="{c}"/>')
        else:
            svg.append(f'<circle cx="{x}" cy="{y}" r="6.7" fill="{c}"/>')
    text(36,46,'识别从 2,048 条增至 8,192 条后，两种方法的差距收窄',26,w=700)
    for x,c,name in [(905,teal,'固定 A'),(1032,ochre,'FOGO')]:
        dot(x,38,c)
        text(x+16,45,name,18,c,w=640)
    text(36,76,'CL4VQA  ·  Vicuna-7B  ·  相同 LCS-558K 投影  ·  seed 42  ·  位置始终训练 64 步',16,grey)
    path(36,97,1142,97)
    path(592,120,592,471)
    maximum=max(60,10*math.ceil(max(float(v) for row in left+right for v in row[1:3])/10))
    for x,rows,title,caption in [(36,left,'同一批 256 道识别题','64 步与 256 步分别训练 2,048 和 8,192 个对话。'),
                                 (625,right,'识别 256 步后，两项完整题库终测','识别后再训练位置，每道题终测一次。')]:
        text(x,135,title,21,w=700)
        text(x,163,caption,15,grey)
        x0=x+159
        for tick in (0,maximum//2,maximum):
            u=x0+185*tick/maximum
            path(u,206,u,468)
            text(u,196,str(tick)+'%',13,grey,'middle')
        text(x+417,196,'正确率',14,grey,'end')
        text(x+512,196,'差值 ± SE',14,grey,'end')
        for j,(label,a,b,d,s) in enumerate(rows):
            assert abs(float(a)-float(b)-float(d))<1.e-5
            y=206+(j+.5)*(262/len(rows))
            text(x,y+6,label,15,w=600 if j+1==len(rows) else 400)
            for v,c,dy in [(a,teal,-11),(b,ochre,11)]:
                u=x0+185*float(v)/maximum
                path(x0,y+dy,u,y+dy,c,2.3)
                dot(u,y+dy,c)
                text(x+417,y+dy+5,fmt(v)+'%',15,c,'end',600)
            text(x+512,y-3,fmt(d,True),17,navy,'end',650)
            text(x+512,y+17,'± '+fmt(s),14,grey,'end')
    path(36,486,1142,486)
    text(36,514,'差值为固定 A 减 FOGO，单位为百分点。SE 按同图问题聚合，仅描述这两条训练轨迹的抽题误差。',15,grey)
    text(36,540,'完整题库没有识别首学测量，不能用子集首学和全库终测估计遗忘。这里的两任务均值与论文十任务 AP 口径不同。',15,grey)
    svg.append('</g></svg>')
    xml='\n'.join(svg)+'\n'
    ElementTree.fromstring(xml)
    (out/'coverage.svg').write_text(xml)


if __name__=='__main__':
    draw(*assemble())
