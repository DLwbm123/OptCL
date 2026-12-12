"""Offline decomposition for the same permanent updates with two deployment rules."""
import json
import csv
from pathlib import Path
from statistics import mean
from math import sqrt
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"response_optimizer"))
from statistics_tools import interval
read=lambda path:json.loads(path.read_text())


def decompose(mat):
    n=len(mat)
    assert n==10 and [len(row) for row in mat]==list(range(1,n+1))
    c,w=[np.array([[mat[i][j][k] for i in (j,n-1)] for j in range(n-1)]) for k in ("seen","within")]
    assert np.all(c<=w)
    loss=lambda x:float((x[:,0]-x[:,1]).mean())
    intra=loss(w)
    competition=-loss(w-c)
    assert abs(intra+competition-loss(c))<1.e-7
    return dict(initial=float(c[:,0].mean()),old=float(c[:,1].mean()),
                loss=loss(c),local=intra,extra=competition)


def instant(a,b,head):
    for t,(left,right) in enumerate(zip(a["matrices"][head],b["matrices"][head])):
        if t==0:
            assert left==right
            continue
        c,w=[np.array([u[k]-v[k] for u,v in zip(left,right)]) for k in ("seen","within")]
        last=a["stages"][t]["checks"][-1]
        cost=last["s"]*sqrt(last["B"]/a["train_per_task"])
        expected=(1.-last["s"])*sqrt(last["A"]/a["train_per_task"])
        assert abs(cost-expected)<1.e-7
        yield dict(step=t+1,price=cost,
                   now=c[-1],local_now=w[-1],comp_now=c[-1]-w[-1],
                   old=c[:-1].mean(),local_old=w[:-1].mean(),comp_old=(c-w)[:-1].mean(),
                   net=c.mean())


def evaluate(folder,title,spec,output):
    tracks={}
    stage={}
    logs=[]
    for order,seed in spec["pairs"]:
        rows={}
        for arm in spec["arms"]:
            r=read(folder/"results"/f"{seed}-{arm}.json")
            assert (r["order"],r["seed"],r["arm"])==(order,seed,arm)
            assert len(r["stages"])==10
            rows[arm]=r
            for k,v in r["matrices"].items():
                values=decompose(v)
                assert abs(r["endpoints"][k]["bwt"]+values["loss"])<1.e-7
                tracks.setdefault(arm+"/"+k,[]).append(values)
        a,b=rows["dual"],rows["block"]
        coeffs=lambda obj:np.array([c["a"] for s in obj["stages"] for c in s["checks"]])
        np.testing.assert_allclose(coeffs(a),coeffs(b),rtol=0,atol=1.e-7)
        for h in ("raw","unit","within","whole"):
            values=list(instant(a,b,h))
            logs.extend(dict(order=order,seed=seed,head=h,**v) for v in values)
            item={k:mean(float(v[k]) for v in values) for k in values[0] if k!="step"}
            stage.setdefault(h,[]).append(item)
    out=HERE/output
    out.mkdir(exist_ok=True)
    with open(out/"deployment.csv","w",newline="") as f:
        w=csv.DictWriter(f,list(logs[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(logs)
    def summary(rows):
        return {k:interval([v[k] for v in rows]) for k in rows[0]}
    full={k:summary(v) for k,v in tracks.items()}
    motion={k:summary(v) for k,v in stage.items()}
    (out/"summary.json").write_text(json.dumps(dict(retention=full,temporary=motion),indent=2,allow_nan=False)+"\n")
    def fmt(v):
        return f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"
    md=["# "+title,"","每条训练流先算九个旧组的平均值。初始指各组刚学完时的统一预测。"
        "后三列为损失，正数表示变差。括号为配对单位上的描述性双侧 t 95% 区间，单位为百分点。","",
        "|更新与读出|初始 %|最终 %|总损失|组内损失|组间竞争增加|",
        "|---|---:|---:|---:|---:|---:|"]
    for name,r in full.items():
        md.append(f"|{name}|{r['initial'][0]:.2f}|{r['old'][0]:.2f}|"+
                  "|".join(fmt(r[k]) for k in ("loss","local","extra"))+"|")
    md+=["","## 保持长期路径相同，只比较部署","",
         "以下改用增益口径。每条序列在第二至第十任务上等权，旧组在各阶段内部等权。"
         "组间列等于统一准确率变化减去组内准确率变化。","",
         "|读出|部署总增益|当期组|其中组内|其中组间|旧组|其中组内|其中组间|",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,r in motion.items():
        md.append(f"|{name}|"+"|".join(fmt(r[k]) for k in
                  ("net","now","local_now","comp_now","old","local_old","comp_old"))+"|")
    md+=["","[逐阶段数据](deployment.csv) · [全部逐项统计](summary.json) · [解释范围](../README.md)"]
    (out/"tables.md").write_text("\n".join(md)+"\n")
    print(output,len(spec["pairs"]),len(logs))


if __name__=="__main__":
    if sys.argv[1:]==["development"]:
        folder=HERE.parent/"cifar100_replication_v65"
        evaluate(folder,"六个新开发流的遗忘来源",read(folder/"lock.json"),"development")
    elif sys.argv[1:]==["complete"]:
        folder=HERE.parent/"cifar100_official_v56"
        spec=read(folder/"lock.json")["cohorts"]
        required=[folder/"results"/f"{seed}-{a}.json" for x in spec.values()
                  for _,seed in x["pairs"] for a in x["arms"]]
        assert len(required)==210 and all(len(read(p)["stages"])==10 for p in required)
        for name,x in spec.items():
            evaluate(folder,x["title"]+"的遗忘来源",x,name)
    else:
        raise SystemExit("choose development or complete")
