"""Two development diagnostics, rendered without plotting dependencies."""
from html import escape
from pathlib import Path
from statistics import mean
from diagnose import read

root=Path("results")
ink="#172b3c"
muted="#496071"
grid="#dbe4e9"
blue="#1266a5"
red="#b73727"
green="#00755d"
orange="#ac5500"


class Drawing:
    def __init__(self,w,h,title,desc):
        self.parts=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-labelledby="title desc">',
                    '<title id="title">'+escape(title)+'</title><desc id="desc">'+escape(desc)+'</desc>',
                    '<rect width="100%" height="100%" fill="#ffffff"/>',
                    '<g font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif" fill="'+ink+'">']
        self.text(32,40,title,24,ink,"start",650)
        self.text(32,70,desc,16,muted)

    def text(self,x,y,value,size=15,color=ink,anchor="start",weight=400):
        self.parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{escape(str(value))}</text>')

    def line(self,x,y,u,v,c=grid,w=1,dash=""):
        extra=f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(f'<path d="M{x} {y}L{u} {v}" stroke="{c}" stroke-width="{w}" {extra}/>')

    def dot(self,x,y,r,color):
        self.parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}"/>')

    def write(self,p):
        self.parts.append('</g></svg>')
        (root/p).write_text("\n".join(self.parts)+"\n")


def lag():
    chart=Drawing(1060,508,"同一批旧任务，学完之后还剩多少准确率？",
                  "固定 T1 至 T5，按又学习了几个任务对齐。每点取两个开发配对与五个任务的平均值。")
    arr=read("lag")
    for panel,(model,title) in enumerate([("transformer","DeiT-Tiny"),("cnn","ResNet-18")]):
        x0=84+panel*520
        x=lambda j:x0+73*j
        y=lambda z:407-z*2.55
        chart.text(x0,115,title+" · v167i",19,ink,"start",600)
        for t in range(0,101,20):
            chart.line(x(0),y(t),x(5),y(t))
            chart.text(x(0)-14,y(t)+5,str(t)+"%",14,muted,"end")
        for j in range(6):
            chart.text(x(j),y(0)+25,j,15,ink,"middle")
        for key,label,col,dash in [("within","原任务十类",green,"7 4"),("seen","全部已见类",blue,"")]:
            a=[mean(float(row[key]) for row in arr if row["model"]==model and row["arm"]=="0" and int(row["lag"])==j) for j in range(6)]
            for i in range(5):
                chart.line(x(i),y(a[i]),x(i+1),y(a[i+1]),col,3,dash)
            for i,w in enumerate(a):
                chart.dot(x(i),y(w),4.6,col)
            chart.text(x(5)+10,y(a[-1])+5,f"{a[-1]:.1f}%",16,col,"start",600)
        chart.text(x(2.5),469,"后续任务数",15,muted,"middle")
    for x,label,col,dash in [(655,"原任务十类",green,"7 4"),(835,"全部已见类",blue,"")]:
        chart.line(x,34,x+38,34,col,3,dash)
        chart.text(x+48,39,label,16,col)
    chart.write("lag.svg")


def hybrid():
    data=read("restore-means")
    vals={(int(z["stage"]),z["group"]):float(z["d_within"]) for z in data
          if z["model"]=="transformer" and z["arm"]=="0"}
    groups=[("r0","图像投影、位置与类别标记"),("r1","编码块 1–4"),("r2","编码块 5–8"),
            ("r3","编码块 9–12 与末层归一化"),("matrix","全部持续矩阵"),("aux","其余持续参数"),
            ("project","只撤销 T1 右基上的位移"),("random","撤销等范数随机方向位移"),("all","全部持续参数")]
    chart=Drawing(1120,571,"DeiT-Tiny 局部恢复实验 · T1 组内准确率变化",
                  "仅在评估副本上恢复到 T1 末。每行独立操作。向右为回升，向左为下降，单位为百分点。")
    import math
    lo=min(-10,10*math.floor(min(vals[t,k] for t in (2,5,10) for k,_ in groups)/10))
    hi=max(20,10*math.ceil(max(vals[t,k] for t in (2,5,10) for k,_ in groups)/10))
    for col,t in enumerate([2,5,10]):
        x0=270+col*280
        x=lambda z:x0+186*(z-lo)/(hi-lo)
        chart.text(x0+90,112,"学完 T"+str(t),17,ink,"middle",600)
        for a in [lo,0,hi]:
            chart.text(x(a),139,str(a),13,muted,"middle")
            chart.line(x(a),148,x(a),542,muted if not a else grid)
        for j,(k,title) in enumerate(groups):
            y=175+j*43
            if col==0:
                chart.text(32,y+5,title,16)
            d=vals[t,k]
            color=green if d>0 else (red if d<0 else muted)
            chart.line(x(0),y,x(d),y,color,4)
            chart.dot(x(d),y,5,color)
            chart.text(x0+248,y+5,f"{d:+.1f}",16,color,"end",600)
    chart.write("recovery.svg")


if __name__=="__main__":
    lag()
    hybrid()
