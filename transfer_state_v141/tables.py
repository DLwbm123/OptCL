"""Descriptive summaries by horizon and model. No independence claims."""
import csv
from pathlib import Path
from statistics import mean,median
out=Path("results")

def values(file,**filters):
    with (out/(file+".csv")).open() as f:
        return [r for r in csv.DictReader(f) if all(v is None or r[k]==v for k,v in filters.items())]

def summarize(file,cols,fn=median,**filters):
    records=values(file,**filters)
    return [fn([float(r[c]) for r in records]) for c in cols.split()]

def table(title,headers,rows):
    lines.append("## "+title)
    lines.append("")
    lines.append("|"+"|".join(headers.split())+"|")
    lines.append("|"+"|".join(["---"]+["---:"]*(len(headers.split())-1))+"|")
    for row in rows:
        lines.append("|"+"|".join(x if isinstance(x,str) else f"{x:.3f}" for x in row)+"|")
    lines.append("")

lines=["# 配对动力学统计","","距离单位为参数空间欧氏长度。表内的倍数和投影均先在每条轨迹内归一化。终点指图像停转后 330 步、语言停转后 60 步。",""]
models={"全部":None,"ResNet-18":"cnn","DeiT-Tiny":"transformer","Qwen":"language"}
lags=["1","5","15","30","end"]
table("停转前的累积效应，中位数","模型 旋转相干度 参数差/修正和 反馈/修正和 方向余弦",
    [[name,*summarize("prefix","coherence gain feedback_rel cosine",kind=k)] for name,k in models.items()])
table("停转后时间响应，中位数","步数 单次长度比 单次余弦 前缀长度比 前缀余弦 持续长度比 持续余弦",
    [[lag,*[x for arm in ["impulse","111","continue"] for x in summarize("trajectory","ratio cosine",arm=arm,lag=lag)]] for lag in ["0"]+lags])
table("终点互换距离相对自然停转漂移，中位数","模型 替换两矩 只替换第一矩 只替换第二矩 两矩单独启动 非加性",
    [[name,*summarize("states","retain_moments remove_first remove_second state_only nonlinear",kind=k)] for name,k in models.items()])
table("预测相对向量误差，均值","步数 原样沿用 D DC DM DV DMV DCMV 事后最小误差",
    [[lag,*[summarize("forecasts","error",mean,lag=lag,model=m)[0] for m in ["carry","D","DC","DM","DV","DMV","DCMV"]],
      summarize("bounds","best_error",mean,lag=lag,model="DCMV")[0]] for lag in lags])
table("终点相对 000 的变化，均值","分支 旧分 新分 旧组内 新组内 旧损失 新损失",
    [[arm,*summarize("outcomes","delta_old delta_new delta_within delta_new_within delta_old_ce delta_new_ce",mean,arm=arm,lag="end")]
     for arm in ("impulse","100","010","001","110","101","011","111","continue")])
table("停止和持续旋转的开发准确率差值，单位为百分点","模型 停转当时旧分 停转当时新分 停转终点旧分 停转终点新分 持续终点旧分 持续终点新分",
      [[name,*[x for a,t in [("111","0"),("111","end"),("continue","end")] for x in
        summarize("outcomes","delta_old delta_new",mean,arm=a,lag=t,kind=k)]] for name,k in models.items()])
(out/"tables.md").write_text("\n".join(lines).rstrip()+"\n")
