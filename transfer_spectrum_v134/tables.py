"""Readable tables of all principal observations, including unmatched arms."""
import csv
import json
from statistics import mean, median
from analyze import models,arms,out,tests,variants

names=dict(cnn="ResNet-18",transformer="DeiT-Tiny",language="Qwen LoRA",
           adam="Adam",muon="Muon",fogo="FOGO",base="原终点",soft="分散",
           sharp="集中",scale="等谱缩小",all="全部")
def read(name):
    with (out/(name+".csv")).open() as f:
        return list(csv.DictReader(f))

def value(rows,k,f=mean):
    return f(float(r[k]) for r in rows if r[k]!="")

def table(title,header,rows):
    rows=list(rows)
    assert rows and all(len(row)==len(header) for row in rows)
    return [f"## {title}","","|"+"|".join(header)+"|","|---|"+"---:|"*(len(header)-1)]+[
        "|"+"|".join(row)+"|" for row in rows]+[""]

def rows_of(rows,model,arm=None,action=None):
    return [r for r in rows if r["setting"]==model and (not arm or r["arm"]==arm)
            and (not action or r["action"]==action)]

def fmt(rows,keys,digits=2,scale=1,f=mean):
    return [f"{scale*value(rows,k,f):.{digits}f}" for k in keys]

def ratio(d):
    return f"{d['correct']}/{d['n']}" if d["n"] else "—"

def tables():
    traj=read("trajectories")
    final=[r for r in traj if r["pct"]=="100"]
    acts=read("endpoints")
    counts=json.loads((out/"decision.json").read_text())["counts"]
    outtext=["# v134 完整对照","","每个模型与优化器组合为两次配对的均值。C 为第一奇异方向占总能量的百分比。S 为谱范数，F 为 Frobenius 范数。先在一次训练中对矩阵取中位数，再对两条流取均值。","","[预案](../protocol.md) · [逐时点](trajectories.csv) · [末端干预](endpoints.csv) · [匹配记录](matches.csv) · [资源](checks.csv)",""]
    data=[]
    geom=[]
    for m in models:
        for a in arms:
            rows=rows_of(final,m,a)
            assert len(rows)==2
            data.append([names[m],names[a]]+fmt(rows,["initial","old","new","forget"])+
                        fmt(rows,["step_c","concentration"],2,100))
            geom.append([names[m],names[a]]+fmt(rows,["step_op","op","fro","coherence","consecutive"],5))
    outtext+=table("原始模型输出，单位为 % 或百分点",["模型","优化器","首次旧分","最后旧分","新分","遗忘","单步 C","累计 C"],data)
    outtext+=table("最后一步和累计位移",["模型","优化器","单步 S","累计 S","累计 F","与此前位移余弦","相邻步余弦"],geom)
    outtext+=table("LoRA 因子与有效权重的累计变化",["优化器","因子 C","乘积 C","因子 S","乘积 S"],
                   [[names[a]]+fmt(rows_of(final,"language",a),["concentration","product_concentration"],2,100)
                     +fmt(rows_of(final,"language",a),["op","product_op"],5) for a in arms])
    for kind,title in (("matched","按新任务成绩匹配"),("final","等训练进度的终点")):
        outtext+=table(title+"，较大指标对应较多遗忘的次数",["模型","累计 C","单步 C","累计 S","累计 F","与此前位移余弦","相邻步余弦","乘积 C"],
                       [[names[m]]+[ratio(counts[kind][m][k]) for k in tests+["product_concentration"]]
                        for m in models+["all"]])
    outtext+=["乘积只看语言，横线表示无可辨对。每个优化器对最多一次，多个对照复用同一条流。",""]
    allpairs=[]
    for r in read("matches"):
        def pair(k):
            return " / ".join(f"{float(r[p+k]):.2f}" for p in ("a_","b_")) if r["a_"+k] else "—"
        allpairs.append([names[r["setting"]],r["seed"],names[r["a"]]+" / "+names[r["b"]],
                         {"new":"新分不匹配","initial":"初始差距大","matched":"已匹配"}[r["status"]]]+
                         [pair(k) for k in ("pct","new","forget")])
    outtext+=table("匹配细节",["模型","种子","方法次序","状态","进度 %","新分","遗忘"],allpairs)
    corr=read("within_run")
    outtext+=table("同一轨迹十个时点与遗忘的 Spearman 相关，按模型取中位数",
                   ["模型","累计 C","单步 C","累计 S","累计 F","与此前位移余弦","相邻步余弦"],
                   [[names[m]]+fmt(rows_of(corr,m),tests,3,1,median) for m in models])
    outtext+=["进度是潜在共同影响因素，此表不提供因果关系。恒定序列无相关系数，详见 [原始值](within_run.csv)。",""]
    outtext+=table("末端干预，每种模型合并六条流",["模型","处理","旧分","新分","累计 C","累计 S","累计 F"],
                   [[names[m],names[v]]+fmt(rows_of(acts,m,action=v),["old","new"])+
                    fmt(rows_of(acts,m,action=v),["concentration"],2,100)+fmt(rows_of(acts,m,action=v),["op","fro"],4)
                    for m in models for v in variants])
    outtext+=table("分散减去各对照，单位为百分点",["模型","对照","旧分差","新分差","通过"],
                    [[names[r["setting"]],names[r["versus"]]]+fmt([r],["old","new"])+
                    ["是" if r["passed"]=="True" else "否"] for r in read("effects")])
    (out/"tables.md").write_text("\n".join(outtext).rstrip()+"\n")

if __name__=="__main__":
    tables()
