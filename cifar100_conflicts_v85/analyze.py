from pathlib import Path
import json
here=Path(__file__).resolve().parent
out=here/"results"
read=lambda p:json.loads(p.read_text())
m=read(out/"316100-dual.json")["matrices"]
ref=read(here.parent/"cifar100_transport_v62/results/316100-dual.json")["matrices"]
assert set(m)=={"unit","within","whole","raw"} and all(m[k]==ref[k] for k in m)
bounds=read(out/"bounds.json")
lines=["# 按任务与读出计算的统一预测上界","","单位为百分数。最后一列是非恒定分数校正的必要二范数相对于原组最高分去均值后二范数的百分比。","","|读出|阶段|统一|组内|损失|冲突损失下界|常数偏移上限|冲突占比|补回一半所需相对范数下界|",
       "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for name,counts in bounds.items():
    for t,r in enumerate(counts,2):
        assert r["n"]==500*t and len(r["pairs"])==t*(t-1)//2
        for k,h in [("local","within"),("correct","seen")]:
            assert abs(sum(c[h]*5 for c in m[name][t-1])-r[k])<1.e-6
        values=[100*r[k]/r["n"] for k in ("correct","local","gap","obstruction","upper")]
        values+=[100*r["fraction"],100*r["rel_lower"]]
        lines.append("|"+name+"|"+str(t)+"|"+"|".join(f"{v:.2f}" for v in values)+"|")
    print(lines[-1])
(out/"tables.md").write_text("\n".join(lines)+"\n")
print("Majority conflict",bounds["within"][-1]["fraction"]>=.5)
