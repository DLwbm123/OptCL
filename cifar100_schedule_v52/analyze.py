from pathlib import Path
import sys
import json

folder = Path(__file__).resolve().parent/"results"
sys.path.insert(0, str(folder.parent.parent/"response_optimizer"))
from statistics_tools import collect,write_tables,delta,interval
from schedule_builder import learn

pairs = [(4300+i,319100+i) for i in range(1,7)]
schedule = json.loads((folder.parent/"schedule.json").read_text())
assert schedule==learn()
for _,seed in pairs:
    d = json.loads((folder/f"{seed}-profile.json").read_text())
    assert all([r["a"] for r in t["checks"]]==schedule[int(i>0)] for i,t in enumerate(d["stages"]))
old = folder.parent.parent/"cifar100_orders_v44/results"
m,b = collect(old,pairs,["block","vector"])
orig,cost = collect(folder,pairs,["profile"])
m.update(orig)
b.update(cost)
cols = ("acc","aaa","af","last","plasticity")
tests = [("block/unit","profile/unit",cols),("block/raw","profile/raw",cols),
         ("profile/unit","vector/unit",cols[:3])]
write_tables(folder,pairs,m,b,tests,"同一开发样本上，分层实时解与预设日程")
passed = all(interval(delta(m,"block/unit","profile/unit",name))[1]>0 for name in ("acc","aaa"))
print("Adaptive advantage",passed)
