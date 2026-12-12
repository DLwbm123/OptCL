"""Descriptive identities on the registered outputs. No training or selection."""
from itertools import product
from pathlib import Path
from statistics import mean
import csv
import math

dest=Path(__file__).resolve().parent/"results"
with (dest/"individual.csv").open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==96
pairs=sorted(set((v["order"],v["seed"]) for v in rows))
assert len(pairs)==6
values={(v["cl"],v["optimizer"],v["head"],(v["order"],v["seed"])):v for v in rows}
assert len(values)==len(rows)


def access(cl,method,head,pair,k):
    return float(values[cl,method,head,pair][k])


out=[]
for cl,comp,head in product(("EWC","DER++"),("Adam","Muon","FOGO"),("within","raw")):
    def get_delta(p,field,h=head):
        return access(cl,"OptCL",h,p,field)-access(cl,comp,h,p,field)
    for p in pairs:
        delta={key:get_delta(p,key) for key in ("acc","old","last","aaa","plasticity","bwt","af")}
        assert math.isclose(delta["acc"],delta["plasticity"]+.9*delta["bwt"],abs_tol=1e-7)
        assert math.isclose(delta["acc"],.9*delta["old"]+.1*delta["last"],abs_tol=1e-7)
        assert math.isclose(get_delta(p,"acc","within")-get_delta(p,"acc","raw"),
                            sum(sign*(access(cl,m,"within",p,"acc")-access(cl,m,"raw",p,"acc"))
                            for m,sign in (("OptCL",1),(comp,-1))),abs_tol=1e-7)
    def avg(field,h=head):
        return mean(get_delta(p,field,h) for p in pairs)
    def count(field,sign=1):
        return sum(sign*get_delta(p,field)>1e-9 for p in pairs)
    out.append(dict(cl=cl,head=head,reference=comp,n=len(pairs),
                    delta_AP=avg("acc"),delta_current=avg("plasticity"),
                    delta_BWT_times_09=.9*avg("bwt"),delta_AF=avg("af"),
                    delta_old_times_09=.9*avg("old"),delta_last_times_01=.1*avg("last"),
                    delta_AAA=avg("aaa"),higher_AP=count("acc"),lower_AF=count("af",-1),
                    higher_old=count("old"),higher_current=count("plasticity"),higher_last=count("last"),
                    within_minus_raw_gap=avg("acc","within")-avg("acc","raw")))
with (dest/"explanation.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(out)
print("72 paired identities, 12 descriptive comparisons")


# Follow the two sides of the comparison through the same 55 cells per stream.
# 'within' in the CSV header is a diagnostic for ANY classifier, including raw.
with (dest/"stages.csv").open() as f:
    stream=list(csv.DictReader(f))
matrix={(x["cl"],x["optimizer"],x["head"],(x["order"],x["seed"]),int(x["stage"]),
         int(x["group"])):x for x in stream}
assert len(matrix)==len(stream)==96*55


def scores(cl,arm,h,p,t,groups):
    z=[matrix[cl,arm,h,p,t,j] for j in groups]
    ap=mean(float(v["seen"]) for v in z)
    local=mean(float(v["within"]) for v in z)
    assert 0<=ap<=local<=100 and local-ap<=mean(float(v["cross"]) for v in z)+1.e-8
    return dict(ap=ap,local=local,penalty=local-ap)


diagnostics=[]
for cl,head,method,p,t in product(("EWC","DER++"),("raw","within"),("Muon","FOGO","OptCL"),pairs,range(1,11)):
    groups={"all":range(1,t+1),"new":[t]}
    if t>1:
        groups["old"]=range(1,t)
    changes={}
    for cohort,indices in groups.items():
        a,b=[scores(cl,m,head,p,t,indices) for m in (method,"Adam")]
        gap={k:a[k]-b[k] for k in a}
        assert math.isclose(gap["ap"],gap["local"]-gap["penalty"],abs_tol=1e-8)
        changes[cohort]=gap["ap"]
        if t==10:
            key={"all":"acc","new":"last","old":"old"}[cohort]
            for m,g in ((method,a),("Adam",b)):
                assert math.isclose(g["ap"],access(cl,m,head,p,key),abs_tol=1e-8)
        diagnostics.append(dict(cl=cl,head=head,method=method,order=p[0],seed=p[1],
                                stage=t,cohort=cohort,method_ap=a["ap"],adam_ap=b["ap"],
                                delta_ap=gap["ap"],delta_local=gap["local"],
                                competition_contribution=-gap["penalty"]))
    assert math.isclose(t*changes["all"],changes["new"]+(t-1)*changes.get("old",0.),abs_tol=1.e-8)

with (dest/"stage_gaps.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(diagnostics[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(diagnostics)

lines=["# 相同阶段与相同分类器下，各方法比 Adam 高多少","",
       "所有数为方法减 Adam，单位为百分点。每个阶段先按六个配对求均差。"
       "只允许在正确组内选类别的准确率为 W，预测全部已见类的真实准确率为 A。"
       "组间竞争损失 Q = W − A，只包括在组内本能答对的样本。每个配对满足 ΔA = ΔW − ΔQ。"
       "下表将 −ΔQ 记为竞争贡献，正数表示被其他组赢走的样本较少。"
       "组内预测只用于诊断，并未给实际模型任务号。","",
       "首次学完对所有任务的对角线取均值，终点对第十阶段的全部组取均值。"
       "胜出按未舍入 AP 严格大于 Adam 计。重复的阶段不当作独立样本。",""]
for cl,head in product(("EWC","DER++"),("raw","within")):
    hh="原始训练头" if head=="raw" else "共同统计读出"
    lines += ["## "+cl+" · "+hh,"",
              "|优化器|时点|准确率差|组内贡献|竞争贡献|",
              "|---|---|---:|---:|---:|"]
    group=[v for v in diagnostics if v["cl"]==cl and v["head"]==head]
    for method in ("Muon","FOGO","OptCL"):
        subset=[x for x in group if x["method"]==method]
        for code,label in (("new","首次学完"),("all","终点")):
            source=[v for v in subset if v["cohort"]==code and (code=="new" or v["stage"]==10)]
            assert len(source)==(60 if code=="new" else 6)
            data=[mean(x[k] for x in source) for k in ("delta_ap","delta_local","competition_contribution")]
            # Report the same roundoff at half cents as the original per-stream summary.
            field="plasticity" if code=="new" else "acc"
            reference=mean(access(cl,method,head,p,field)-access(cl,"Adam",head,p,field) for p in pairs)
            assert math.isclose(data[0],reference,abs_tol=1.e-8)
            data[0]=reference
            lines+=["|"+method+"|"+label+"|"+"|".join(f"{u:+.2f}" for u in data)+"|"]
    lines+=["","|阶段|OptCL 整体差|旧组差|当前组差|高于 Adam 的配对数|","|---|---:|---:|---:|---:|"]
    for t in range(1,11):
        part=[x for x in group if x["method"]=="OptCL" and x["stage"]==t]
        cols=[]
        for cohort in ("all","old","new"):
            numbers=[x["delta_ap"] for x in part if x["cohort"]==cohort]
            assert len(numbers)==(0 if t==1 and cohort=="old" else 6)
            if cohort=="all":
                n=sum(v>1.e-9 for v in numbers)
            cols.append(f"{mean(numbers):+.2f}" if numbers else "—")
        lines+=["|"+str(t)+"|"+"|".join(cols)+f"|{n}/6|"]
    lines+=[""]
lines+=["[各配对原始差](stage_gaps.csv) · [逐阶段计数](stages.csv) · [报告](../report_zh.md)"]
(dest/"competition.md").write_text("\n".join(lines)+"\n")
print(len(diagnostics),"contrasts against Adam, all decompositions verified")
