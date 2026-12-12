import json
from statistics import mean
from pathlib import Path

folder = Path(__file__).resolve().parent/"results"
lines = ["# 完整与缩减面板","",
         "每次实际的旧分数位移上限为半径加混合前向的误差范数，按样本数开方和历史组数开方归一。"
         "圆盘取定理一左边除以右边，理论上至多为 1。最后一轮的旧开发面板只看该组自己的旧十行。","",
         "|变体|修正 MB|Adam MB|读出 MB|最大圆盘比|平均旧代理/上限半径|当前面板实际/含误差上限|旧图实际/当前实际|旧图超过当前界|",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for arm in ("full","sketch","compact"):
    data = json.loads((folder/f"316100-{arm}.json").read_text())
    stages = data["stages"]
    checks = [c for s in stages[1:] for c in s["checks"]]
    assert len(checks)==135
    if arm=="full":
        prior = json.loads((folder.parent.parent/"cifar100_secant_v40/results/316100-memory.json").read_text())
        assert all(prior["matrices"][h]==mat for h,mat in data["matrices"].items())
    bound = lambda r: r["radius_twice"]/2 + r["nonlinear"]
    disk = max(c["disk"] for c in checks)
    assert disk<1.00001 and max(c["actual"]/bound(c) for c in checks)<1.0001
    mb = [max(t[k] for t in stages)/1.e6 for k in ("state","opt","analytic")]
    outside = sum(r["past"]>bound(r["checks"][-1]) for r in stages[1:])
    old = mean(r["past"]/r["checks"][-1]["actual"] for r in stages[1:])
    vals = [disk,mean(2*c["old"]/c["radius_twice"] for c in checks),
            mean(c["actual"]/bound(c) for c in checks),old]
    lines.append(f"|{arm}|"+"|".join(f"{m:.2f}" for m in mb)+"|"+"|".join(f"{v:.4f}" for v in vals)+
                 f"|{outside}/9|")
(folder/"certificate.md").write_text("\n".join(lines)+"\n")
print("\n".join(lines[-3:]))
