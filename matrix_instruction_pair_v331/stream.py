"""Match the single-modality 2 x 16 length grouping of the two upstream ranks."""
import io, json, random, time, zipfile
from pathlib import Path
from PIL import Image
import torch

def build(cfg, base, k):
    name = cfg['tasks'][k]
    def load(kind):return json.loads((base/'qa'/f'{kind}_q_{name}.json').read_text())
    train, test = load("train"), load("test")
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(cfg["seed"])).tolist()
    b = cfg["batch"]
    size = min(cfg["training"][k],len(order))
    def words(i):
        return sum(len(t["value"].split()) for t in train[i]["conversations"])
    batches = []
    for start in range(0,size,b):
        ids = sorted(order[start:min(start+b,size)],key=words,reverse=True)
        if len(ids)%2:
            ids=ids+[order[0]]
        halves=[[],[]]
        lengths=[0,0]
        for i in ids:
            r=lengths.index(min(lengths))
            halves[r].append(train[i])
            lengths[r]+=words(i)
            if len(halves[r])==len(ids)//2:lengths[r]=float("inf")
        batches.append(halves)
    order_test=random.Random(cfg['seed']+100+k).sample(range(len(test)),cfg["evaluation"][k])
    return batches,[test[i] for i in order_test]

class Images:
    def __init__(self,base):
        self.base=base
        self.zips={}

    def __call__(self,sample):
        path=Path(sample['image'])
        kind=path.parent.name
        assert kind in ('train2014','val2014')
        local=self.base/'head'/path.name
        archive=self.base/(kind+'.zip')
        deadline=time.monotonic()+720
        while not local.is_file() and not archive.is_file():
            if time.monotonic()>deadline:raise TimeoutError("required COCO image still unavailable")
            time.sleep(2)
        if local.is_file():
            raw=local.read_bytes()
        else:
            if kind not in self.zips:self.zips[kind]=zipfile.ZipFile(archive)
            raw=self.zips[kind].read(kind+'/'+path.name)
        with Image.open(io.BytesIO(raw)) as img:return img.convert("RGB")
