"""Count repeated images for descriptive paired uncertainty, without exporting file names."""
from collections import Counter
import json
import os
from pathlib import Path

from stream import build

root=Path(__file__).resolve().parent


def groups(cfg,assets):
    keys={}
    report=[]
    train,test=[],[]
    for k,name in enumerate(cfg["tasks"]):
        batches,ev=build(cfg,assets,k)
        learn=[r for pair in batches for side in pair for r in side]
        def image_id(row):
            return int(Path(row["image"]).stem.rsplit("_",1)[-1])
        sampled=[image_id(x) for x in learn]
        questions=[image_id(x) for x in ev]
        ids=[keys.setdefault(im,len(keys)) for im in questions]
        train.append(set(sampled))
        test.append(set(questions))
        counts=Counter(ids)
        report.append(dict(name=name,train_n=len(learn),train_unique=len(train[-1]),
                           test_n=len(questions),test_unique=len(test[-1]),
                           test_repeated=sum(v>1 for v in counts.values()),
                           max_repeats=max(counts.values()),groups=ids))
    return dict(tasks=report,train_both=len(train[0]&train[1]),test_both=len(test[0]&test[1]),
                train_test=len((train[0]|train[1])&(test[0]|test[1])),total_test_images=len(keys))


if __name__=="__main__":
    info=groups(json.loads((root/"plan.json").read_text()),Path(os.getenv("ASSETS",root/"assets")))
    assert info["train_test"]==0
    text=json.dumps(info,ensure_ascii=False)+"\n"
    assert len(text)<10000
    (root/"results"/"sample.json").write_text(text)
    print("train overlap",info["train_both"],"train vs test",info["train_test"],
          "eval overlap",info["test_both"],"eval images",info["total_test_images"])
