from pathlib import Path
import json
import sys
from statistics import mean

here = Path(__file__).resolve().parent
data = here/"results"
cfg = json.loads((here/"lock.json").read_text())
sys.path.insert(0,str(here.parent/"response_optimizer"))
from statistics_tools import collect,delta,interval,write_tables

pairs,arms = cfg["pairs"],cfg["arms"]
primary = cfg["primary"]
a = primary+"/within"
columns = ("acc","aaa","af","old","last","plasticity")
m,c = collect(data,pairs,arms,transports=cfg["transports"])
for _,seed in pairs:
    heads = json.loads((data/f"{seed}-frozen.json").read_text())["matrices"]
    assert heads["unit"]==heads["within"]==heads["whole"]
against = ["frozen/within","adam/raw","adam/within","vector/within","profile/within","block/within",
           primary+"/unit",primary+"/whole"]
if primary!="dual":
    against.append("dual/within")
comparisons = [(a,k,columns) for k in against]
comparisons += [(primary+"/raw","adam/raw",columns),(primary+"/unit","frozen/unit",columns)]
comparisons += [(k+"/within",k+"/unit",columns) for k in arms if k not in ("frozen",primary)]
write_tables(data,pairs,m,c,comparisons,"六个新类序上的同读出配对")


def diff(r,k):
    return interval(delta(m,a,r,k))


f = diff("frozen/within","acc")
gates = dict(frozen_gain=f[0]>=2,frozen_lower=f[1]>0,frozen_aaa=diff("frozen/within","aaa")[0]>0)
for key,n in [("acc",0),("aaa",0),("old",2),("last",-1),("plasticity",-1)]:
    x = diff("adam/raw",key)[0]
    gates["adam_"+key] = x>0 if n==0 else x>=n
mechanism = (diff("block/within","last")[0]>0 and
             all(diff("block/within",k)[0]>=-1. for k in ("acc","aaa")))
fixed = all(diff(r+"/within",k)[1]>0 for k in ("acc","aaa") for r in ("vector","profile"))
decision = dict(gates=gates,qualifies=all(gates.values()),temporal=mechanism,adaptive=fixed)
print(decision)
(data/"decision.json").write_text(json.dumps(decision,indent=2)+"\n")
