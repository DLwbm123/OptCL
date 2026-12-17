"""Panel A uses all matched transitions. Panel B uses the actual final-task logs."""
import csv
from pathlib import Path
from statistics import mean

out=Path(__file__).resolve().parent/"results"


def data(file):
    return list(csv.DictReader((out/file).open()))


def draw():
    curve=data("curves.csv")
    stages=data("prefix.csv")
    gap=data("gaps.csv")
    ink,slate,blue,green,orange,gray="#122f49","#52687b","#24689c","#01755b","#ae462e","#e3e9ef"
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1360" height="806" viewBox="0 0 1360 806" role="img">',
         '<title>百类共享头的首次切换和旧组迁移</title>',
         '<desc>第十任务第一轮后旧组正确率回升到 17.90%，到第三轮降到 0.77%。回放旧图正确率 100%，旧组留出正确率 2.12%。</desc>',
         '<rect width="1360" height="806" fill="white"/>',
         '<g font-family="Arial, PingFang SC, Noto Sans CJK SC, Microsoft YaHei, sans-serif">']
    def label(x,y,txt,size=20,color=ink,weight=400,anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{color}">{txt}</text>')
    def rect(x,y,w,h,c):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
    def line(x,y,xx,yy,c=gray,w=1):
        svg.append(f'<line x1="{x}" y1="{y}" x2="{xx}" y2="{yy}" stroke="{c}" stroke-width="{w}"/>')
    def dot(x,y,c,r=5):
        svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')
    def val(table,k,stage,epoch=None):
        xs=[float(r[k]) for r in table if int(r["stage"])==stage
              and (epoch is None or int(r["epoch"])==epoch)]
        assert len(xs)==2
        return mean(xs)
    label(46,58,"学到新组时，旧组的短暂回升很快消失",34,ink,700)
    label(47,98,"CIFAR-100 共享头重建   /   统一步幅   /   DER++   /   两颗种子的训练集留出均值   /   正确率（%）",20,slate)
    line(46,124,1314,124,ink,2)
    label(46,170,"换组对旧组平均正确率的影响",24,ink,700)
    label(730,170,"第十任务前九轮",24,ink,700)
    for x,title,c in [(50,"进入前",slate),(180,"第 1 轮后",green),(350,"第 3 轮后",orange),
                      (740,"旧九组",green),(889,"当前十类",blue)]:
        dot(x+6,209,c,6)
        label(x+23,216,title,18,slate)
    y=lambda acc:532-3.5*acc
    for k in range(0,81,20):
        for l,r in [(88,625),(762,1295)]:
            line(l,y(k),r,y(k),gray if k else slate)
            label(l-12,y(k)+6,str(k),17,slate,400,"end")
    for t in range(2,11):
        x=112+(t-2)*61
        a=val(stages,"ap",t-1)
        b=val(curve,"old",t,1)
        c=val(curve,"old",t,3)
        line(x-13,y(a),x,y(b),slate,1.7)
        line(x,y(b),x+13,y(c),orange,1.7)
        dot(x-13,y(a),slate)
        dot(x,y(b),green)
        dot(x+13,y(c),orange)
        label(x,561,str(t),18,slate,400,"middle")
    label(354,598,"新任务编号",18,slate,400,"middle")
    label(1035,598,"第十任务的训练轮次",18,slate,400,"middle")
    for name,c in (("old",green),("new",blue)):
        prev=None
        for t in (1,3,5,7,9):
            x=825+(t-1)*55
            acc=val(curve,name,10,t)
            if prev:
                line(*prev,x,y(acc),c,3)
            prev=(x,y(acc))
            dot(x,y(acc),c,5)
            if name=="old":
                label(x,561,str(t),18,slate,400,"middle")
            if t in (1,3,9):
                label(x-(12 if t==1 else 0),y(acc)+(5 if t==1 else -17),f"{acc:.2f}",18,c,700,
                      "end" if t==1 else "middle")
    rect(45,633,1270,103,"#eff5fa")
    sample=[r for r in gap if r["group"]=="old"]
    for x,k,title,c in [(69,"replay","旧图回放区",ink),(399,"held","旧图留出集",orange)]:
        label(x,672,title,19,slate)
        label(x,714,f'{val(sample,k,10):.2f}%',29,c,700)
    label(717,672,"学完十组，同一个模型对两批旧图的判断相差 97.88 点。",20,ink,600)
    label(717,709,"96.20% 的留出旧图被预测为最新十类。",19,slate)
    label(46,778,"每次进入新任务前后只比较相同的旧样本。不同任务编号的旧组数量不同。该图用于机制诊断，没有按留出准确率选择模型。",18,slate)
    svg.append("</g></svg>")
    (out/"transition.svg").write_text("\n".join(svg)+"\n")


if __name__=="__main__":
    draw()
