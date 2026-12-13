"""Read the paired records and make the compact, fully stratified tables."""
from analyze import cfg, signals, kinds, sides, out
import csv
from statistics import mean

labels=dict(cnn="ResNet-18",transformer="DeiT-Tiny",language="Qwen LoRA",
            boundary="边界梯度",current="当前旧梯度",random="随机",eligible="全部有效流",
            excluded="未学会首任务的 Qwen 与 FOGO",left="左",right="右",both="双侧",
            adam="Adam",muon="Muon",fogo="FOGO")


def load(file):
    with (out/(file+".csv")).open() as stream:
        return list(csv.DictReader(stream))


def table(title,head,rows):
    return ["## "+title,"","|"+"|".join(head)+"|","|---|"+"---:|"*(len(head)-1)]+[
           "|"+"|".join(row)+"|" for row in rows]+[""]


def fmt(r,*keys):
    return [f"{float(r[k]):+.2f}" for k in keys]


def tables():
    data=load("summary")
    result=["# 固定奇异值的干预结果","",
            "[逐次记录](trials.csv) · [两次坐标配对均值](paired.csv) · [按模型分组](summary.csv) · [误差上界](checks.csv)","",
            "准确率变化均为百分点。旧分差为正表示少遗忘。正向使用预定符号，反向取其相反数。随机组没有优先方向。胜负按每条流两次配对的均值计算，未列出的为平局。相对随机是正向减随机两端的平均成绩。",""]
    for model in kinds+["eligible","excluded"]:
        rows=[]
        extra=[]
        for r in data:
            if r["kind"]!=model:
                continue
            start=[labels[r["signal"]],labels[r["side"]]]
            rows.append(start+[r["wins"]+"/"+r["losses"]]+
                        fmt(r,"contrast_old","contrast_new","base_delta_old","base_delta_new",
                            "random_delta_old","random_delta_new"))
            extra.append(start+[f"{float(r['abs_gap']):.2f}"]+
                         fmt(r,"contrast_within","contrast_nll")+
                         [f"{float(r['distance'])*100:.2f}%"])
        result+=table(labels[model],["信号","侧","胜/负","正反旧分差","正反新分差","比原点旧分","比原点新分","比随机旧分","比随机新分"],rows)
        result+=table(labels[model]+"的辅助诊断",["信号","侧","旧分差绝对值均值","组内正反旧分差","正反旧损失差","相对旋转距离"],extra)
    result+=["相对旋转距离是每个矩阵变化量与原位移量的 Frobenius 范数之比，再按矩阵和干预等权平均。绝对值先在每一对干预上计算。当前旧梯度是旧训练面板在新位置的梯度，不是开发数据。",""]
    rows=[]
    for arm in cfg["arms"]:
        for side in sides:
            for signal in signals[:2]:
                group=[r for r in load("paired") if r["eligible"]=="True" and r["arm"]==arm and
                       r["signal"]==signal and r["side"]==side]
                rows.append([labels[arm],labels[signal],labels[side],str(len(group))]+
                            [f"{mean(float(r[k]) for r in group):+.2f}" for k in
                             ("contrast_old","base_delta_old","base_delta_new")])
    result+=table("按优化器分组的描述性结果",["优化器","信号","侧","流数","正反旧分差","比原点旧分","比原点新分"],rows)
    result+=["FOGO 的有效流只有两个图像模型，不能据此在不同优化器间排名。"]
    (out/"tables.md").write_text("\n".join(result).rstrip()+"\n")


if __name__=="__main__":
    tables()
