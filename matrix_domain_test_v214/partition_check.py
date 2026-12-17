"""Count partition overlap by original dataset row. Never open an image or a label score."""
import csv
from collections import Counter
import json
from pathlib import Path
import numpy as np


def run():
    here=Path(__file__).resolve().parent
    earlier=here.parent/"transfer_matrix_v169"/"data"
    source=here.parent/"visual_benchmark_v170"/"data"
    assert (source/"pixels.npy").samefile(earlier/"domains.npy")
    labels=json.loads((source/"index.json").read_text())["index"]
    rows={int(r["row_id"]):r for r in csv.DictReader((earlier/"partition.csv").open())}
    assert len(rows)==9991 and sorted(i for a in labels.values() for i,_ in a)==list(range(9991))
    assert all(rows[i]["domain"]==d and int(rows[i]["label"])==c for d,a in labels.items() for i,c in a)
    def partition(seed):
        rng=np.random.RandomState(seed)
        train,test=set(),set()
        for d in ("photo","art_painting","cartoon","sketch"):
            a=labels[d]
            for target in range(7):
                ids=np.array([i for i,c in a if c==target],dtype=np.int64)
                rng.shuffle(ids)
                n=max(1,int(round(.2*len(ids))))
                test.update(ids[:n].tolist())
                train.update(ids[n:].tolist())
        assert len(test)==1998 and len(train)==7993 and not test.intersection(train)
        return test
    result=[]
    a,b=partition(0),partition(1)
    for label,idx in [("seed_0",a),("seed_1",b),("both",a&b),("either",a|b)]:
        z=Counter(rows[i]["partition"] for i in idx)
        result.append(dict(formal_test=label,total=len(idx),**{k:z[k] for k in ("train","cal","decision","test")}))
        assert sum(list(result[-1].values())[2:])==len(idx)
    print(result)
    with (here/"results"/"overlap.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,list(result[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)


if __name__=="__main__":
    run()
