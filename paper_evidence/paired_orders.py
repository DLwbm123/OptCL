"""Reconcile the single disclosed look with the completed four-way comparison."""
from pathlib import Path
from itertools import product
from statistics import mean,stdev
import csv

folder=Path(__file__).resolve().parent
data=folder.parent/"cifar100_combinations_v103"/"results"
interim=folder.parent/"cifar100_combinations_v102"/"execution_zh.md"
arms=("Adam","Muon","FOGO","OptCL")
heads=("raw","within")
orders=("4551","4552","4553")
seeds=("339101","339102")
methods=("EWC","DER++")
measures=("acc","af","plasticity","last","old","aaa")


def read():
    with (data/"individual.csv").open() as fp:
        rows=list(csv.DictReader(fp))
    by={(r["head"],r["cl"],r["optimizer"],r["order"],r["seed"]):r for r in rows}
    assert len(rows)==len(by)==96 and set(by)==set(product(heads,methods,arms,orders,seeds))
    return by


def score(by,head,cl,arm,subset):
    items=[by[head,cl,arm,order,seed] for order,seed in product(subset,seeds)]
    stats={}
    for k in measures:
        x=[float(z[k]) for z in items]
        stats[k]=mean(x)
        if k in ("acc","af"):
            stats[k+"_sd"]=stdev(x)
    return stats


def verify(by):
    compared=set()
    for line in interim.read_text().splitlines():
        bits=line.strip("|").split("|")
        if bits[0] not in heads or len(bits)!=9:
            continue
        key=tuple(bits[:3])
        assert key[2]!="Adam" and key not in compared
        compared.add(key)
        expected=[float(q) for cell in bits[3:] for q in cell.split(" ± ")]
        actual=score(by,*key,orders[:1])
        assert len(expected)==len(actual)==8
        assert all(abs(v-w)<=.00050001 for v,w in zip(actual.values(),expected)),key
    assert compared==set(product(heads,methods,arms[1:]))


def write(by):
    entries=[]
    notes=["# 加上 Adam 以后，各个类别顺序下的结果","",
           "[完整组合报告](../cifar100_combinations_v103/report_zh.md) · "
           "[当时查看的三方数据](../cifar100_combinations_v102/execution_zh.md) · "
           "[按类序统计的数值表](shuffled/orders.csv) · [复算程序](paired_orders.py)","",
           "每个类序均有 339101 和 339102 两个训练种子。首个类序 4551 的三方结果曾经提前查看一次。"
           "本次在全批结束后对照最终训练记录，12 行共 96 个汇总数全部与当时披露的精度一致。"
           "Adam 后来单独登记并补齐全部配置。每种优化器给出 AP（%）/ AF（百分点），最后一列为 OptCL 减去同设置 Adam 的 AP 差（百分点）。"
           "粗体标出各行平均 AP 最高者。未进行新的假设检验。",""]
    sections=[("raw","原始训练头"),("within","共同统计读出")]
    for h,title in sections:
        notes+=["## "+title,"","|设置|类序|Adam|Muon|FOGO|OptCL|相对 Adam|",
                "|---|---|---:|---:|---:|---:|---:|"]
        for cl in methods:
            for subset,label in [([o],o) for o in orders]+[(orders[1:],"后两序均值"),(orders,"全体均值")]:
                stats={a:score(by,h,cl,a,subset) for a in arms}
                maximum=max(v["acc"] for v in stats.values())
                cells=[cl,label]
                for a,v in stats.items():
                    entries.append(dict(head=h,cl=cl,orders="+".join(subset),runs=2*len(subset),
                                        optimizer=a,**v,ap_vs_adam=v["acc"]-stats["Adam"]["acc"],
                                        af_vs_adam=v["af"]-stats["Adam"]["af"]))
                    ap=f'{v["acc"]:.2f}'
                    if v["acc"]==maximum:
                        ap=f"**{ap}**"
                    cells.append(f'{ap} / {v["af"]:.2f}')
                cells.append(f'{stats["OptCL"]["acc"]-stats["Adam"]["acc"]:+.2f}')
                notes.append("|"+"|".join(cells)+"|")
        notes+=[""]
    notes+=["两个读出共享训练轨迹。后两序均值只用于检查首序观察能否延续，不能当作独立确认。"
            "全体均值仍按预设的三个顺序、每序两个种子计算。AP 为十个任务全部学完后的统一准确率，"
            "AF 为前九个任务在阶段结束时的最高准确率与最后准确率之差的均值。"
            "差值均在未舍入数据上计算。CSV 中标准差跨该行包含的训练流。",""]
    (folder/"orders_zh.md").write_text("\n".join(notes))
    with (folder/"shuffled"/"orders.csv").open("w",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=list(entries[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(entries)


if __name__=="__main__":
    observations=read()
    verify(observations)
    write(observations)
