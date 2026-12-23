"""Pair the two orders within each seed before drawing the six independent contrasts."""
import csv
from decimal import Decimal, ROUND_HALF_UP
from html import escape
import math
from pathlib import Path
from statistics import mean
import xml.etree.ElementTree as ET

root=Path(__file__).resolve().parent/'results'


def read(key):
    with (root/(key+'.csv')).open() as f:
        return list(csv.DictReader(f))


def signed(v):
    x=Decimal(str(v)).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)
    return ('+' if x>0 else '')+str(x).replace('-','−')


def make():
    rows=read('summary')
    seeds=read('seeds')
    assert len(rows)==6 and len(seeds)==36
    rows.sort(key=lambda z:(z['model'],('proposal','random','endpoint').index(z['against'])))
    w,h=1270,650
    ink,sub,line,shade,teal,orange='#172e48','#475e75','#cedae2','#eef3f6','#016b65','#a34d23'
    content=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-labelledby="head desc">',
             '<title id="head">PACS 固定步长和一阶下降量后的方向对照</title>',
             '<desc id="desc">每行以真实历史减去对照，横轴是旧域净下降的差值。六个点是每颗种子在正反域序上的均值。短竖线是六颗种子的均值，横线是配对区间。</desc>',
             f'<rect width="{w}" height="{h}" fill="white"/>',
             '<g font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">']

    def label(x,y,s,colour=ink,size=17,weight=400,anchor="start"):
        content.append(f'<text x="{x}" y="{y}" fill="{colour}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(s))}</text>')

    def line_at(x,y,u,v,color=line,size=1):
        content.append(f'<path d="M {x} {y} L {u} {v}" stroke="{color}" stroke-width="{size}"/>')

    def rect(x,y,b,l,c):
        content.append(f'<rect x="{x}" y="{y}" width="{b}" height="{l}" rx="6" fill="{c}"/>')

    label(36,45,'历史方向对旧域保持的贡献',size=28,weight=700)
    label(36,78,'PACS  ·  共享七类预测  ·  无回放  ·  每颗种子先平均正反域序  ·  所有差值均为真实历史减对照，单位为百分点',sub,17)
    rect(32,103,1206,44,shade)
    label(47,131,'架构',sub,16,600)
    label(190,131,'方向对照',sub,16,600)
    label(534,131,'旧域净下降差，越靠左保留越好',sub,16,600,'middle')
    cols=[817,931,1033,1124,1205]
    for x,name in zip(cols,('下降差','下降减少','AP 差','首学差','末域差'),strict=True):
        label(x,131,name,sub,16,600,'middle')
    left,right=315,751
    bound=max(1.5,*[abs(float(t['end_loss'])) for t in seeds],
              *[abs(float(t[k])) for t in rows for k in ('lo','hi')])
    limit=max(2,math.ceil(bound*1.07))
    if limit>6:
        limit=2*math.ceil(limit/2)

    def pos(v):
        return (left+right)/2+(right-left)*v/(2*limit)

    for d in (-limit,-limit/2,0,limit/2,limit):
        x=pos(d)
        line_at(x,180,x,513,sub if d==0 else line,1.5 if d==0 else 1)
        label(x,171,(f'{d:g}').replace('-','−'),sub,14,400,'middle')
    line_at(34,345,1236,345)
    names={'proposal':'原提议','random':'同谱随机','endpoint':'净位移'}
    for i,row in enumerate(rows):
        y=207+55*i+(4 if i>=3 else 0)
        if i%3==1:
            label(46,y+6,('ResNet-18','DeiT-Tiny')[i//3],ink,19,700)
        label(190,y+6,names[row['against']],ink,17,500)
        points=[float(v['end_loss']) for v in seeds if all(v[k]==row[k] for k in ('model','against'))]
        a,b,m=map(float,(row['lo'],row['hi'],row['end_loss']))
        assert len(points)==6 and abs(mean(points)-m)<1.e-5 and a<=m<=b
        c=teal if m<0 else orange
        line_at(pos(a),y,pos(b),y,c,2.5)
        for t in (a,b):
            line_at(pos(t),y-5,pos(t),y+5,c,1.7)
        line_at(pos(m),y-10,pos(m),y+10,c,4)
        for j,q in enumerate(points):
            yy=y+[-16,-10,-5,5,10,16][j]
            content.append(f'<circle cx="{pos(q)}" cy="{yy}" r="4" fill="{ink}" stroke="white" stroke-width=".9"/>')
        for j,(x,name) in enumerate(zip(cols,['end_loss','D_wins','ap','learn','last'],strict=True)):
            val=row[name]+'/6' if j==1 else signed(float(row[name]))
            label(x,y+6,val,c if j==0 else ink,17,650 if j in (0,2) else 400,'middle')
    label(46,452,'仅供诊断',orange,15,650)
    line_at(34,527,1236,527)
    label(36,560,'每个圆点代表一颗训练种子。粗竖线是均值，横线为六颗种子的配对 t 区间（95%）。下降减少列给出净下降更小的种子数。',sub,16)
    label(36,589,'每一步都匹配本条轨迹上真实历史解的长度和总梯度内积。方向对照仍使用历史提供的标量，无法检验完全移除历史的影响。',sub,16)
    label(36,618,'AP 为四域终点等权均值，首学为四域各自刚学完时的均值。DeiT-Tiny 存在写回超限，全部 48 条仅供诊断。',sub,16)
    content.append('</g></svg>')
    s='\n'.join(content)+'\n'
    ET.fromstring(s)
    (root/'directions.svg').write_text(s)


if __name__=='__main__':
    make()
