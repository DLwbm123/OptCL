from pathlib import Path
import json
import sys
from statistics import mean
root = Path(__file__).resolve().parent
out = root/"results"
sys.path.insert(0,str(root.parent/"cifar100_transfer_v35"))
from tables import summary

read = lambda f:json.loads(f.read_text())
ref = summary(read(next(root.parent.glob("*v40/results/316100-memory.json")))["matrices"]["unit"])
adam = summary(read(next(root.parent.glob("*v34/results/316100-adam.json")))["matrix"])
lines = ["# 真实网络路径与分类器留一约束", "",
         "每项只使用当次 4,500 张训练图估计。独立开发正确率为该任务学完时所有已见类共同竞争的正确率。"
         "入口只含十类，路径上另列组内和全部已见类别。", "",
         "|方案|组|入口 %|原解 %|全提议 %|s|选中 %|选中组内 %|目标 %|达到|独立开发 %|",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
for arm in ("entry","parity","fixed"):
    run = read(out/f"316100-{arm}.json")
    scores = summary(run["matrices"]["unit"])
    selected = []
    achieved = []
    for j,stage in enumerate(run["stages"][1:],2):
        log = stage["checks"][-1]
        assert len(stage["checks"])==15
        p = log["path"]
        c = log["entry"]["correct"]
        i = int(8*log["s"])
        floor = ([c]*9 if arm=="entry" else [2*r["within"]-4500 for r in p])
        gaps = [r["correct"]-t for r,t in zip(p,floor)]
        assert i == (2 if arm=="fixed" else max(range(9),key=lambda k:min(0,gaps[k])))
        selected.append(i/8)
        achieved.append(gaps[i]>=0)
        x = [c,p[0]["correct"],p[8]["correct"]]
        target = f"{floor[i]/45:.2f}" if arm!="fixed" else "—"
        flag = ("是" if gaps[i]>=0 else "否") if arm!="fixed" else "—"
        val = run["matrices"]["unit"][j-1][-1]["seen"]
        lines.append(f"|{arm}|{j}|"+"|".join(f"{s/45:.2f}" for s in x)+
                     f'|{i/8:.3f}|{p[i]["correct"]/45:.2f}|{p[i]["within"]/45:.2f}|{target}|{flag}|{val:.2f}|')
    meets = (scores[0]>=54.62 and scores[1]>64.82 and scores[0]>=ref[0]-1 and scores[1]>=ref[1]-1
             and scores[3]>=adam[3]+2 and all(scores[k]>=adam[k]-1 for k in (4,5)))
    print(arm,round(mean(selected),4),sum(achieved) if arm!="fixed" else "-",selected,meets)
(out/"paths.md").write_text("\n".join(lines)+"\n")
