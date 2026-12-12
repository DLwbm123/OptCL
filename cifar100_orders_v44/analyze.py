"""Only run on the complete development confirmation set."""
import sys
from pathlib import Path
import json
from statistics import mean

folder = Path(__file__).resolve().parent/"results"
sys.path.insert(0, str(folder.parent.parent/"response_optimizer"))
from statistics_tools import collect, write_tables, interval, delta

arms = ["frozen","block","vector","scalar","constant","adam"]
pairs = [(4300+i, 319100+i) for i in range(1,7)]
tracks, budget = collect(folder, pairs, arms)
main = "block/unit"
two = ("acc","aaa")
comparisons = [(main, "frozen/unit", two+("af",)),
               (main, "adam/raw", two+("af","old","last","plasticity")),
               (main, "vector/unit", two+("af","plasticity")),
               (main, "scalar/unit", two+("af","plasticity")),
               ("scalar/unit", "constant/unit", two+("af","plasticity")),
               ("block/raw", "vector/raw", two+("last","plasticity")),
               ("block/raw", "adam/raw", two+("last","plasticity"))]
write_tables(folder, pairs, tracks, budget, comparisons, "六个未见类序与训练种子的开发确认")


def difference(right, key):
    return delta(tracks, main, right, key)


acc, low, _ = interval(difference("frozen/unit","acc"))
gates = {"frozen_acc": acc>=2, "frozen_low": low>0, "frozen_aaa":mean(difference("frozen/unit","aaa"))>0}
for col,threshold in [("acc",0), ("aaa",0), ("old",2), ("last",-1), ("plasticity",-1)]:
    x = mean(difference("adam/raw",col))
    gates["adam_"+col] = x>0 if threshold==0 else x>=threshold
dynamic = all(interval(difference("vector/unit",col))[1]>0 for col in two)
results = dict(gates=gates, qualifies=all(gates.values()), adaptive_over_fixed=dynamic)
print(results)
(folder/"decision.json").write_text(json.dumps(results,indent=2)+"\n")
