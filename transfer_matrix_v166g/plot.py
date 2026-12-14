"""Generate the paired trade-off and uncertainty plot from published CSV only."""
import csv
from decimal import Decimal, ROUND_HALF_UP
from html import escape
from pathlib import Path

root = Path(__file__).resolve().parent/"results"
def rows(name):
    with (root/name).open() as f:
        return list(csv.DictReader(f))


points = [r for r in rows("effects.csv") if r["arm"]=="adaptive" and r["ref"]=="muon"]
stats = {(r["ref"],r["metric"]):r for r in rows("intervals.csv") if r["arm"]=="adaptive"}
assert len(points)==24
ink,muted,grid,good,bad,deep = "#14293a","#4b6171","#dce5ea","#008775","#c34c26","#405caa"
items = ['<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="614" viewBox="0 0 1240 614">',
         '<title>新配对的旧类、新类准确率差与成对重采样区间</title>',
         '<rect width="1240" height="614" fill="#ffffff"/>',
         '<g font-family="Arial, PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif">']
def text(x,y,s,size=16,fill=ink,anchor="start",bold=False):
    items.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{650 if bold else 400}">{escape(s)}</text>')

def line(x,y,u,v,color=grid,w=1,dash="none"):
    items.append(f'<line x1="{x}" x2="{u}" y1="{y}" y2="{v}" stroke="{color}" stroke-width="{w}" stroke-dasharray="{dash}"/>')

def fmt(x):
    return format(Decimal(str(x)).quantize(Decimal(".01"),rounding=ROUND_HALF_UP),"+.2f").replace("-","−")

text(34,42,"v166g    新旧类别的表现差异",27,ink,bold=True)
text(34,74,"CIFAR-100 开发集   /   ResNet-18   /   两个十类任务   /   24 组新类序和训练种子",17,muted)
line(34,93,1206,93)
line(634,116,634,564)
text(35,132,"A    每个点表示一组配对",21,ink,bold=True)
text(35,163,"纵轴为新类准确率差，横轴为旧类准确率差",16,muted)
X = lambda v: 324+17*v
Y = lambda v: 380-16*v
for tick in range(-15,16,5):
    line(X(tick),Y(-8),X(tick),Y(12),grid if tick else muted,1.4 if not tick else 1)
    text(X(tick),532,str(tick),14,muted,"middle")
for tick in range(-8,13,4):
    line(X(-15),Y(tick),X(15),Y(tick),grid if tick else muted,1.4 if not tick else 1)
    text(55,Y(tick)+5,str(tick),14,muted,"end")
line(X(-12),Y(12),X(8),Y(-8),muted,1.5,"5 5")
for r in points:
    x,y = X(float(r["old"])),Y(float(r["new"]))
    col = good if float(r["avg"])>0 else bad
    desc = f'{r["order"]}    旧分 {fmt(r["old"])}    新分 {fmt(r["new"])}'
    items.append(f'<circle cx="{x}" cy="{y}" r="5.8" fill="{col}" stroke="white" stroke-width="1.2"><title>{desc}</title></circle>')
    if r["order"] in ("5443","5448","5460"):
        text(x+(-10 if r["order"]=="5460" else 10),y+(18 if r["order"]=="5443" else -10),r["order"],14,col,
             "end" if r["order"]=="5460" else "start",True)
win = sum(float(r["avg"])>0 for r in points)
text(69,565,f"●  均分提高 {win} 组",16,good,bold=True)
text(228,565,f"●  均分下降 {len(points)-win} 组",16,bad,bold=True)
text(390,565,"虚线表示均分不变",16,muted)
text(666,132,"B    平均差与 95% 配对自助区间",21,ink,bold=True)
text(666,163,"横轴向右表示改善，遗忘以减少量表示",16,muted)
xx = lambda v: 866+41*v
for tick in range(-2,7,2):
    line(xx(tick),185,xx(tick),506,muted if not tick else grid,1.4 if not tick else 1)
    text(xx(tick),531,str(tick),14,muted,"middle")
for j,(ref,key,label) in enumerate([("muon","old","旧类准确率"),("muon","new","新类准确率"),
                                     ("muon","avg","两组均分"),("muon","af","遗忘减少"),
                                     ("static","avg","均分差 *")]):
    item = stats[ref,key]
    v,l,h = (float(item[k]) for k in ("mean","low","high"))
    if key=="af":
        v,l,h = -v,-h,-l
    y = 211+60*j+(20 if j==4 else 0)
    col = deep if j==4 else good
    text(668,y+6,label,16,ink)
    line(xx(l),y,xx(h),y,col,4)
    for r in (l,h):
        line(xx(r),y-6,xx(r),y+6,col,2)
    items.append(f'<circle cx="{xx(v)}" cy="{y}" r="6.7" stroke="white" stroke-width="1.3" fill="{col}"/>')
    text(1196,y+6,fmt(v),18,col,"end",True)
line(666,430,1205,430,grid)
text(667,565,"*  仅此行与不读历史的固定日程比较",16,deep)
text(35,599,"除星号行外，差值均为 adaptive 相对 Muon 的变化，单位为百分点。",15,muted)
items.append("</g></svg>")
(root/"paired.svg").write_text("\n".join(items)+"\n")
