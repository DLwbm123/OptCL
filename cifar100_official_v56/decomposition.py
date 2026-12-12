"""Descriptive paired decomposition, without feature or per-image access."""
from pathlib import Path
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT/"results"
sys.path.insert(0,str(ROOT.parent/"response_optimizer"))
from statistics_tools import collect,delta,interval


def fmt(v):
    m,lo,hi = interval(v)
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def compute(m,spec):
    p = spec["primary"]
    h = "/"+spec["head"]
    methods = spec["arms"]
    diff = lambda a,b,key="acc":np.array(delta(m,a,b,key))
    lines = ["# 统一分类差异来自哪里","",
             "以下各行都是同序列、同训练种子配对的描述性差值，单位为百分点。方括号是逐项双侧 t 95% 区间。"
             "不再用这些分解选择分支或改变主要判断。","",
             "## 学会时与学会后","",
             "各组等大，所以最终准确率精确等于十次学完当前组的平均值加 0.9 倍后向迁移。"
             "最后一列是历史最高值比学完时高出的幅度之差，可解释 AF 与负 BWT 为何不同。","",
             "|左侧减右侧|末轮差|刚学会的贡献|后续变化的贡献|历史峰值相对初值之差|",
             "|---|---:|---:|---:|---:|"]
    pairs = [(p+h,b+h) for b in ("fogo","adam","frozen","offline","profile","block","dual")
             if b!=p and b in methods]
    pairs += [(p+"/raw",b+"/raw") for b in ("fogo","adam","offline")]
    pairs += [(p+h,b+"/raw") for b in ("fogo","adam")]
    if "lifted" in methods:
        pairs += [("lifted"+head,"fogo"+head) for head in (h,"/raw")]
    for a,b in pairs:
        end,new,back,forget = [diff(a,b,k) for k in ("acc","plasticity","bwt","af")]
        np.testing.assert_allclose(end,new+.9*back,rtol=0,atol=1.e-8)
        lines.append(f"|{a} − {b}|{fmt(end)}|{fmt(new)}|{fmt(.9*back)}|{fmt(forget+back)}|")
    lines += ["","## 更新与读出之间的交互","",
              "交互为同读出差减原始头差，等于两方各自更换读出的收益之差。"
              "两次拟合的规则相同，学习到的分类器参数和输入表示可以不同。","",
              "|左侧减右侧|原始头差|同读出差|左侧换读出收益|右侧换读出收益|交互|",
              "|---|---:|---:|---:|---:|---:|"]
    contrasts = [(p,b) for b in ("fogo","adam","offline","block","profile") if b!=p]
    if "lifted" in methods:
        contrasts += [("lifted","fogo")]
    for a,b in contrasts:
        raw = diff(a+"/raw",b+"/raw")
        shared = diff(a+h,b+h)
        x,y = diff(a+h,a+"/raw"),diff(b+h,b+"/raw")
        np.testing.assert_allclose(shared-raw,x-y,rtol=0,atol=1.e-8)
        lines.append(f"|{a} − {b}|{fmt(raw)}|{fmt(shared)}|{fmt(x)}|{fmt(y)}|{fmt(x-y)}|")
    lines += ["","## 同等时间尺度的固定规则","",
              "表中比较双时间尺度实现与两部分都从开发流预先固定的实现，另列不启用临时位移的情形。"
              "关注多大幅度的差值仍与数据相容。未拒绝零差不表示等效。","",
              "|比较|ACC|AAA|AF|首次学会|第十组|","|---|---:|---:|---:|---:|---:|"]
    contrasts = [("dual","offline"),("block","profile")]
    if p!="dual":
        contrasts.append((p,"offline"))
    keys = ("acc","aaa","af","plasticity","last")
    if {"static","hybrid"}<=set(methods):
        contrasts += [("dual","static"),("hybrid","offline"),("dual","hybrid"),("static","offline")]
    for a,b in contrasts:
        lines.append(f"|{a} − {b}|"+"|".join(fmt(diff(a+h,b+h,k)) for k in keys)+"|")
    if {"static","hybrid"}<=set(methods):
        x,y,z,v = (s+h for s in ("dual","static","hybrid","offline"))
        lines += ["|两因素交互|"+"|".join(fmt(diff(x,y,k)-diff(z,v,k)) for k in keys)+"|","",
                  "交互按 (dual − static) − (hybrid − offline) 计算。只有固定排列做全因子分解。"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    for folder,spec in json.loads((ROOT/"lock.json").read_text())["cohorts"].items():
        tracks,_ = collect(DATA,spec["pairs"],spec["arms"],official=True,transports=spec["transports"])
        report = compute(tracks,spec)
        (DATA/folder/"decomposition.md").write_text(report)
        print(folder,"equal-size task identity and readout interactions verified")
