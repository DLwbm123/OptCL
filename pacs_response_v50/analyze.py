"""Apply the shared-head development gate, without access to decision or test data."""
from pathlib import Path
import json
from statistics import mean

root = Path(__file__).resolve().parent
folder = root/"results"
prior = root.parent/"pacs_gate_v16/results"
read = lambda f:json.loads(f.read_text())
old = read(prior/"lock.json")
choice = read(folder/"selection.json")["selected"]
summary = {}
lines = ["# 共享标签迁移的双向校准","",
         "只用 v16 训练与校准划分。每个顺序一个相同训练种子，跨顺序等权平均。"
         "AP 为最终两个域平均准确率，AF 为旧域在全部轮次的峰值减最终值。"
         "新域均值是第二域每轮更新并提交后的准确率均值。","",
         "|方法|倍率|顺序|AP %|AF pp|旧域学完 %|新域最终 %|新域均值 %|",
         "|---|---:|---|---:|---:|---:|---:|---:|"]
keys = ("ap","af","old","new","auc")
for arm,m in [("adam",old["adam"]),("muon",old["muon"]),("fogo",old["fogo"])]+[
        ("response",r) for r in (.5,1.,2.)]:
    runs = []
    for i in range(2):
        data = read(folder/f"cal-316010-{i}-{m}.json" if arm=="response"
                    else prior/f"cal-316010-{i}-{arm}-{m}-none.json")
        assert len(data["curve"])==30
        if arm=="response":
            assert len(data["checks"])==15
            assert all(c["loss"]<=c["base"]+1.e-6 and c["kkt"]<1.e-6 for c in data["checks"])
            ref = read(prior/f"cal-316010-{i}-adam-{m}-none.json")
            assert all(a["acc"]==b["acc"] for a,b in zip(data["curve"][:15],ref["curve"][:15]))
        runs.append(data)
        lines.append(f"|{arm}|{m}|"+"→".join(data["order"])+"|"+"|".join(f"{data[k]:.2f}" for k in keys)+"|")
    stats = {k:mean(x[k] for x in runs) for k in keys}
    lines.append(f"|{arm}|{m}|均值|"+"|".join(f"{stats[k]:.2f}" for k in keys)+"|")
    if arm!="response" or m==choice:
        summary[arm] = stats
d = {k:summary["response"][k]-summary["fogo"][k] for k in keys}
gates = [d["af"]<0] + [d[k]>=-1. for k in ("ap","new","auc")]
decision = dict(selected=choice,delta=d,qualifies=all(gates),summary=summary)
(folder/"decision.json").write_text(json.dumps(decision,indent=2)+"\n")
(folder/"tables.md").write_text("\n".join(lines)+"\n")
print("\n".join(r for r in lines if "均值|" in r))
print(choice,d,all(gates))
